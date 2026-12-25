// The host <-> kernel ABI of pc-kernels: per-prime constants, launch argument structs and the KernelTable.
// Every struct here is mirrored field for field by `#[repr(C)]` structs in `src/args.rs`, with size asserts on both
// sides. Change a layout = bump PC_KERNELS_ABI and change the mirror in the same commit.
//
// Word-generic data: every polynomial / table pointer is `void*` and is read as the instantiation's word W
// (uint16_t, uint32_t or uint64_t). Strides and offsets are in units of W words, never bytes. A row is N = 2^16 words.
// Pointers to index tables (rows, prime ids, digit maps, automorphism exponents, seeds) are always 32-bit.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

#define PC_KERNELS_ABI 36u
#define PC_RING_ABI 8u
// the ring tables (RingTable) are compiled once per ring size with -DPC_LOGN; everything else is N = 2^16
#ifndef PC_LOGN
#define PC_LOGN 16
#endif
#define PC_N (1 << PC_LOGN)

// ------------------------------------------------------------------------------------------------ PrimeConst
// One entry per prime id, in device global memory (table indexed by prime id). Built for ONE word size (the
// Barrett constant depends on it); every ModMul strategy reads the same table, so a table works for any MM of
// its word: the kernels' contract is the same normal-form residues in and out under every strategy, and every
// strategy also needs the double-word Barrett constant for its lazy accumulators. 64 bytes, 8-aligned.
// pc-core's per-strategy host consts (modmul.rs) differ; at W = u32 the first 16 bytes here equal its Barrett64Const
// (p, pad = 0, mu = floor(2^64/p)). Host side builds this table with pc_kernels::PrimeConst::new(p, word_bits).
//   off  field      meaning
//    0   p          the prime (< 2^(BITS-1); Barrett32 at W=u32 additionally needs p < 2^30)
//    8   mu_lo      low 64 bits of floor(2^(2*BITS) / p)   (u16: floor(2^32/p), u32: floor(2^64/p),
//                   u64: low word of floor(2^128/p), computed as floor((2^128-1)/p))
//   16   mu_hi      high 64 bits of floor(2^(2*BITS) / p)  (u64 only; 0 for u16/u32)
//   24   neal_mu    floor(2^(2*bits + 1) / p)               (Barrett32 = FIDESlib Neal_mult_32, mu_new with NEIL)
//   32   bits       bit_width(p)
//   36   word_bits  BITS of the word this entry was built for (16, 32 or 64); kernels do not read it, checks do
//   40   mont_pinv  -p^-1 mod 2^BITS                        (Montgomery)
//   48   mont_r2    2^(2*BITS) mod p                         (Montgomery: R^2, converts a REDC result back)
//   56   split      u32: 2^32 mod p (low word), floor((2^32 mod p) 2^32 / p) (high word); other words 0
struct PrimeConst {
    uint64_t p;
    uint64_t mu_lo;
    uint64_t mu_hi;
    uint64_t neal_mu;
    uint32_t bits;
    uint32_t word_bits;
    uint64_t mont_pinv;
    uint64_t mont_r2;
    uint64_t split;
};
static_assert(sizeof(PrimeConst) == 64, "PrimeConst layout");

// ------------------------------------------------------------------------------------------------ common views
// Row set of the element-wise kernels: the Q rows [0, nq) and, when np > 0, the special rows [qmax, qmax + np);
// grid row y -> row index (== prime id) y < nq ? y : qmax + (y - nq).
struct RowSet {
    int32_t nq, np, qmax, pad;
};
static_assert(sizeof(RowSet) == 16, "RowSet layout");

// Polynomial part `part` of ciphertext c, row r at base + c*ct_stride + part*part_stride + r*N (words).
struct PolyRef {
    void* base;
    uint64_t ct_stride, part_stride;
};
static_assert(sizeof(PolyRef) == 24, "PolyRef layout");

// ------------------------------------------------------------------------------------------------ NTT
// In-place negacyclic NTT of `nrows` rows: row i at base + roff[i]*N, prime id rprime[i]. OpenFHE order (CT,
// bit-reversed output; GS inverse with N^-1 folded in). Twiddle tables: [prime id][N] words in bit-reversed index
// order (fw[m + i] = psi^brev(m + i)), with Shoup companions; ninv/ninvs: [prime id]. `chunk` rows per launch pair
// (both passes of a chunk run back to back so the intermediate stays in L2; 0 = all rows at once).
// ABI 11 (the 2^16 kernels; the ring tables ignore both):
//   soff non-null: the first pass reads row i from src + soff[i]*N instead (out of place: base gets the result), the
//   sum mod p of snum (>= 1) such rows sstride words apart;
//   epi != 0 (forward only): the last pass stores f(v) instead of the transform v of row i, at word r = roff[i]*N + e
//   of eout, with x = the sum mod p of ex[r + j xstride] (j < xnum, >= 1), s = es[prime id] (Shoup companion ess):
//     1: eout[r] = (x - v) s            (ModDown's last step: (x - conv) P^-1)
//     2: eout[r] = d[r] + (x - v) s     (the same, accumulated: d = ed, or eout when ed is null; ABI 12)
//     3: eout[r] = x s + v              (the rescale's combine: alpha x + the correction)
//     5: eout[r] = f (d[r] w + (x - v) s) + k   (u32, erows 0, one x: ModDown, or ModDown with a rescale, with what follows it)
//        w = eouts[0][prime id], Shoup companions eouts[1] (null: 1); f = xnum (1 or 2); k = eouts[2][prime id] (null: 0) on
//        rows erow0 + i < xstride of the launch
//   lazy: 1 when every prime of the launch is below 2^30: lazy butterflies at u32 (same canonical result); 2 when
//   every prime is below 2^28: the forward transform's words grow to 16p between its few reductions.
// ABI 17: an inverse transform with es non-null scales row i by es[i] (Shoup companion ess[i]) in place of N^-1 (a
// per-row constant folded into the last pass: N^-1 times the base conversion's pre factor of the row).
struct NttArgs {
    void* base;
    const uint32_t* roff;
    const int32_t* rprime;
    const void* fw;
    const void* fws;
    const void* iw;
    const void* iws;
    const void* ninv;
    const void* ninvs;
    const PrimeConst* pr;
    int32_t nrows, chunk;
    const void* src;
    const uint32_t* soff;
    void* eout;
    const void* ex;
    const void* es;
    const void* ess;
    int32_t epi, snum;
    uint64_t sstride;
    int32_t xnum, lazy;
    uint64_t xstride;
    const void* ed;
    // grouped epilogue outputs (erows > 0): row i of the launch stores at eouts[(erow0 + i) / erows] + r in place of eout + r
    // (r = the row's word offset in base; each pointer is biased by its own rows' place there)
    // epi 4: epi 3 with a buffer per ciphertext for x too (at most 4 ciphertexts): x at eouts[4 + (erow0 + i) / erows] + r
    void* eouts[8];
    int32_t erows, erow0;
};
static_assert(sizeof(NttArgs) == 248, "NttArgs layout");
// lazy | NTT_HALVES (with lazy = 2): rprime[i] == rprime[i + nrows / 2] for the first half; words do not depend on it
constexpr int32_t NTT_HALVES = 256;

// ------------------------------------------------------------------------------------------------ BConv
// Batched fast base conversion (coefficient domain), one launch for many jobs (digits x ciphertexts):
//   y_i = x_i * pre_i mod s_i (i < nsrc <= 16);  out_t = sum_i y_i * M[i][t] mod t;
//   prescaled jobs (ABI 17): y_i = x_i as stored (the INTT's last pass multiplied by pre_i);
//   exact jobs: v = sum_i y_i * rb_i (double FMA, source order), u = floor(v + 0.5), out_t -= u * (B mod t).
// The pool is an array of W words. Pool layout at pool_off (all counts in W words):
//   src_row[nsrc], src_prime[nsrc], pre[nsrc], tgt_row[ntgt], tgt_prime[ntgt], M[nsrc][ntgt],
//   (exact) rb[nsrc] as double (8/sizeof(W) words each, first one 8-byte aligned in the pool), bmod[ntgt],
//   (exact, ABI 30) c[nsrc] = floor(2^59 / s_i) as uint64_t (the first 8-byte aligned): u from integers (bconv.cuh).
// Bound: nsrc * (max p - 1)^2 < 2^(2*BITS) (lazy accumulation in the double word); split exact jobs of the kind kernels
// add u (t - B mod t), u <= nsrc, to the sum.
struct BconvJob {
    uint32_t src_off, dst_off;  // limb offsets (units of N) into src / dst
    uint32_t nsrc, ntgt;
    uint32_t pool_off;          // W words
    uint32_t exact;
    uint32_t prescaled;  // ABI 17: 1 = the source rows hold y_i = x_i pre_i already (folded into the INTT)
    uint32_t split;      // ABI 17: 1 = u32 words, every target < 2^30: the sums reduced as hi 2^32 + lo (ABI 30: exact in kind kernels)
};
static_assert(sizeof(BconvJob) == 32, "BconvJob layout");

// kind (ABI 21): 0 any jobs; 13, 14 or 15 (ABI 30: also 1 to 4) (u32 words): every job exact with that many sources (a
// kernel of that body alone, launch() in bconv.cuh); the wide kernel ignores it
// pad & 1 (0 is always right): every job is split, has at most 16 sources (15 when exact) and source primes below 2^31 (bconv_tcl.cuh)
// pad & 2 (0 is always right): every job has its table (bconv_table.cuh) in the pool, its place in BconvJob::split >> 1
struct BconvArgs {
    const void* src;
    void* dst;
    const BconvJob* jobs;
    const void* pool;
    const PrimeConst* pr;
    int32_t njobs, max_tgt;
    int32_t kind, pad;
    // ABI 35, host memory, null: none. The jobs again where all are prescaled, have a table and read consecutive rows, for
    // bconv_quick.cuh: src_off the first source's row, prescaled the shift of the exact jobs' u (bconv_table.cuh, TAB_SHIFT)
    const BconvJob* hjobs;
};
static_assert(sizeof(BconvArgs) == 64, "BconvArgs layout");
// inst/tc05.cu: the conversion of u32 words on tcgen05, at most `most` targets a block; -2: not on this card
extern "C" int pc_bconv_tc05(const BconvArgs* a, int most, cudaStream_t s);
// inst/bconv_line.cu: the one-wave conversion of a short launch, gx x gy x njobs blocks: whole lines, constants from the plan's tables, or both
extern "C" int pc_bconv_line(const BconvArgs* a, int line, int tab, int gx, int gy, cudaStream_t s);
// inst/bconv_quick.cu: the one-wave conversion with its loads in one round; fp & 1: u, fp & 2: the last quotient in doubles (sm_100), fp & 8: QuickJobs::fill; -2: not these jobs
extern "C" int pc_bconv_quick(const BconvArgs* a, int fp, int gx, int gy, cudaStream_t s);

// ------------------------------------------------------------------------------------------------ element-wise
// One struct for the four row-set kernels; grid = (N/256, rows of rs, K*nparts).
//   ew_add:     out = a + b (sub: a - b)
//   ew_scale:   out = a * sc[row] (Shoup companion scs); special rows written as 0 when zero_p
//   ew_sub_mul: out = (a - b) * sc[row]  (ModDown / ModDown+rescale epilogue in the NTT domain)
//   ew_copy:    out = a; with sub = 2 (tests) out counts, per part and row, where a and b differ (elem.cuh, ew_diff)
struct EwArgs {
    PolyRef out, a, b;
    RowSet rs;
    const void* sc;
    const void* scs;
    const PrimeConst* pr;
    int32_t K, nparts, sub, zero_p;
};
static_assert(sizeof(EwArgs) == 128, "EwArgs layout");

// ew_many: out[i] = a[i] (+ b[i]) (+ c[i]) for n polynomials given by pointer (Q rows 0..nrows, row r at + r*N words);
// a null b / c is skipped; out may alias its own sources. Grid = (N/1024, nrows, n).
constexpr int PC_EWM_MAX = 48;
struct EwManyArgs {
    void* out[PC_EWM_MAX];
    const void* a[PC_EWM_MAX];
    const void* b[PC_EWM_MAX];
    const void* c[PC_EWM_MAX];
    const PrimeConst* pr;
    int32_t n, nrows;
};
static_assert(sizeof(EwManyArgs) == 4 * PC_EWM_MAX * 8 + 16, "EwManyArgs layout");

// submul_many (ABI 28): out[i] = (a[i] - b[i]) * t[row] for n polynomials given by pointer (rows as ew_many; t one
// table, row r at + r*N words, a general ModMul product as mul_table). Grid = (N/1024, nrows, n).
struct SubMulManyArgs {
    void* out[PC_EWM_MAX];
    const void* a[PC_EWM_MAX];
    const void* b[PC_EWM_MAX];
    const void* t;
    const PrimeConst* pr;
    int32_t n, nrows;
};
static_assert(sizeof(SubMulManyArgs) == 3 * PC_EWM_MAX * 8 + 24, "SubMulManyArgs layout");

// BSGS plaintext dot of an LT stage in the extended basis, K <= 8 ciphertexts sharing the plaintext reads:
//   res[c][j][part] = sum_{i < bstep} rot[c][i][part] * pt[bstep*j + i]   (j < gstep; diagonals >= npts skipped)
// rot (c, i) at rot.base + c*rot.ct_stride + i*rot_stride; res (c, j) at res.base + c*res.ct_stride + j*res_stride.
// pts[d]: diagonal d's rows (ptw words per row; Q rows then special rows from pt_prow), read at the compact index
// (enc = 0xFFFFFFFF full; (enc >> 24) == 0x7F: idx >> (enc & 0xFF); else idx & enc).
struct PtDotArgs {
    PolyRef rot, res;
    uint64_t rot_stride, res_stride;
    const void* const* pts;
    const PrimeConst* pr;
    RowSet rs;
    int32_t npts, bstep, gstep, K;
    int32_t ptw, pt_prow;
    uint32_t enc;
    int32_t pad;
};
static_assert(sizeof(PtDotArgs) == 128, "PtDotArgs layout");

// ------------------------------------------------------------------------------------------------ key switching
// Batched hybrid key-switch inner product, K ciphertexts x R keys per launch (each key element read once):
//   s1 = sum_d D_d[t][i] a_{r,d}[t][i],  s0 = C0[t][i] + sum_d D_d[t][i] b_{r,d}[t][i]
// D_d[t] = c1 itself when t is in digit d, else the NTT'd ModUp output; C0: c0_mode 0 none, 1 P*c0 on Q rows,
// 2 c0 extended; c0_mode | KS_ACC (ABI 16): (s0, s1) added onto the outputs' words. Outputs written at
// automorph_slot(autok[r], i) (k = 1: identity). Grid row y -> prime id rows[y].
constexpr int32_t KS_ACC = 4;
// c0_mode | KS_SUM: ks_dot_seg (u32, K = 1) sums its R rotations into rotation 0's output (other dot launchers refuse it)
constexpr int32_t KS_SUM = 8;
// c0_mode | KS_RIDE (scheduling only, the host ignores it; not with KS_ACC): the dot is launched dependent on the ModDown's
// conversion, which shares no word with it, runs beside it, and ends after it (arith.cuh DepScope), so that whoever waits for
// the dot also waits for the conversion
constexpr int32_t KS_RIDE = 16;
// c0_mode | KS_FENCE (scheduling only): never launched dependent, whatever PC_TUNE_DEP says. The dot before a riding one: dependent
// launches stack several deep, and the riding dot reads the ModUp without waiting, so that must be done when this one starts
constexpr int32_t KS_FENCE = 32;
// c0_mode | KS_QUIET (scheduling only): the dot never declares that the next grid may start (arith.cuh DepScope). For a dot on
// a stream that another stream joins by an event: the join's follower is a dependent launch there, and its own wait covers only
// its own stream's last grid
constexpr int32_t KS_QUIET = 64;
struct KsArgs {
    const void* c1;
    const void* modup;
    const void* c0;
    void* out0;
    void* out1;
    const void* const* kb;  // per key r: [digit][prime id][N]
    const void* const* ka;
    const uint32_t* autok;
    const uint32_t* rows;
    const int32_t* digit_of;  // prime id -> digit (Q rows), -1 special
    const void* pmod;         // prime id -> P mod t (mode 1), Shoup in pmods
    const void* pmods;
    const PrimeConst* pr;
    uint64_t ct_stride, mu_ct_stride, mu_digit_stride, out_ct_stride, out_rot_stride, key_digit_stride;
    int32_t K, R, ndig, c0_mode, nq, nrows;
};
static_assert(sizeof(KsArgs) == 176, "KsArgs layout");

// Subring switch (ABI 29) of K polynomials over nrows rows, the first nq Q rows and then special rows: c1 raised to
// those rows splits into its sub coefficient classes (digit j: the exponents = j mod sub), and the key's `a` of
// digit j is X^-j a_j(X^sub), so sum_j D_j a_j has exponents = 0 mod sub only.
// pack_split (coefficient form): row y of polynomial c read at q + c*q_stride + y*N (y < nq) or
// p + c*p_stride + (y - nq)*N; digit j written at out + c*out_stride + (j*nrows + y)*N (apart from the sources).
struct PackSplitArgs {
    const void* q;
    const void* p;
    void* out;
    uint64_t q_stride, p_stride, out_stride;
    int32_t K, sub, nq, nrows;
};
static_assert(sizeof(PackSplitArgs) == 64, "PackSplitArgs layout");

// pack_dot (evaluation form): s1 = sum_j D_j a_j, s0 = sum_j D_j b_j (+ pmod c0 on the Q rows), row y at prime id
// rows[y]. D as pack_split's out (dig, dig_stride); kb / ka [digit][row y][N]; c0 and the outputs in prime-id rows,
// polynomial c at + c*ct_stride / + c*out_ct_stride.
struct PackDotArgs {
    const void* dig;
    const void* kb;
    const void* ka;
    const void* c0;
    void* out0;
    void* out1;
    const uint32_t* rows;
    const void* pmod;
    const void* pmods;
    const PrimeConst* pr;
    uint64_t dig_stride, ct_stride, out_ct_stride;
    int32_t K, sub, nq, nrows;
};
static_assert(sizeof(PackDotArgs) == 120, "PackDotArgs layout");

// Fused relin epilogue on Q rows: dst = f (dst + (dot - conv) binv) [+ k on part 0], f = 2 when dbl.
struct EpiArgs {
    void* dst;
    const void* conv;
    const void* binv;
    const void* binvs;
    const void* k;  // per-row constant (nullptr: none)
    uint64_t part_stride;
    int32_t dbl, pad;
    // ABI 11: dst's old value scaled by alpha[row] first (Shoup companion alphas; nullptr: 1): with binv = (B q)^-1 and
    // alpha = q^-1 the epilogue is ModDown fused with the rescale by q (dst holds c, the conversion is from B and q)
    const void* alpha;
    const void* alphas;
};
static_assert(sizeof(EpiArgs) == 72, "EpiArgs layout");

// A set of switching keys read straight from their stored form (KeyTab, ABI 4; see the seeded keys section).
struct KeyTab {
    const void* const* kb;         // per key: b storage
    const uint32_t* const* seed;   // per key: 8-word KSKA seed of `a`
    uint64_t row_words;            // words per stored row: W words (bits == 0) or u32 words (packed)
    int32_t bits;                  // 0 = dense W rows, else packed value width (u32 instantiations only)
    int32_t q_top;                 // highest Q prime id the keys hold; -1 = full layout (slot = prime id)
    int32_t srows;                 // slots per digit = q_top + 1 + |P|
    int32_t nregen;                // digits [0, nregen) regenerate `a`, the rest read the resident dense `a` (full
                                   // layout) through cts.ka / ks.ka per key and the args' key_digit_stride
                                   // KEY_STORED: no digit regenerates; dense rows only, `a` (cts.ka / ks.ka) and `b`
                                   // (cts.kb / ks.kb) both in the key's slot order, key_digit_stride = srows * N
};
static_assert(sizeof(KeyTab) == 40, "KeyTab layout");
constexpr int32_t KEY_STORED = -1;

// Relin inner product with the key's `a` regenerated from its seed (KSKA expander, see KskExpandArgs); K <= 4; no
// automorphism, no c0 term. `b`: key 0 of `key` read in place when key.kb is set (ABI 7: dense / packed / banded as
// stored; key.seed / nregen unused, the seed is `seed`), else ks.kb[0] (dense prime-id rows). use_epi: write through
// EpiArgs instead of out0/out1; `add` (ABI 7, epilogue only): + add on both parts (laid out as dst), after dbl / k.
struct KsRegenArgs {
    KsArgs ks;
    const uint32_t* seed;  // 8 words
    EpiArgs epi;
    int32_t use_epi, pad;
    KeyTab key;
    const void* add;
};
static_assert(sizeof(KsRegenArgs) == 312, "KsRegenArgs layout");

// Expander, ChaCha12 counter mode, state words 12..15 = (block counter, w13, w14, tag); FROZEN at u32 and u64.
// u32 (FIDESlib KSKA lane): w13 = d, w14 = p, tag "KSKA"; slot s -> block s/16 word s%16; a value v is accepted when
// v < floor((2^32-1)/p)*p, else retried at block counter + t*N/16 (t = 1..15); output v mod p.
// u64 (FIDESlib KSKB lane): w13 = d ^ hi32(p) << 4 (= (d & 0xF) | hi32(p) << 4 for d < 16), w14 = lo32(p),
// tag "KSKB" (= "KSKA" + 1); slot s -> words 2j, 2j+1 (little-endian) of block s/8, j = s%8; retry stride N/8;
// threshold floor((2^64-1)/p)*p. Needs dnum <= 16 and p < 2^60. Host twins: pc_core::keys::{kska_expand, kskb_expand}.
// u16 (not frozen): 32 values per block (halves), w14 = p.
// ksk_expand: out[d][m][N] for d < dnum, m < nmod (prime ids prime_ids[m]), w13 = d, tag "KSKA" (0x4b534b41).
struct KskExpandArgs {
    void* out;
    const uint32_t* seed;
    const int32_t* prime_ids;
    const PrimeConst* pr;
    int32_t nmod, dnum;
    // ABI 11: digits d0..dnum only, digit d at out + (d - d0) * nmod * N
    int32_t d0, pad;
};
static_assert(sizeof(KskExpandArgs) == 48, "KskExpandArgs layout");

// Fused CtS stage core: hoisted baby rotations + BSGS plaintext dot in the extended basis, gather form, K cts (groups
// of kmax in {1, 2, 4, 8}), G <= 2 giant steps. See cts.cuh for the formula.
struct CtsArgs {
    const void* x;      // ct c at x + c*ct_stride, c1 at + part_stride
    const void* modup;  // ct c at + c*mu_ct_stride, digit d at + d*mu_digit_stride
    void* res;          // ct c, giant j at res + (c*G + j)*ct_stride
    const void* const* kb;  // baby i >= 1: key i-1, [digit][prime id][N]
    const void* const* ka;
    const uint32_t* kinv;   // baby i >= 1: inverse automorphism exponent
    const void* const* pts;
    const uint32_t* rows;
    const int32_t* digit_of;
    const void* pmod;
    const void* pmods;
    const PrimeConst* pr;
    uint64_t ct_stride, part_stride, mu_ct_stride, mu_digit_stride, key_digit_stride;
    int32_t K, B, G, npts, ndig, nq, nlive, ptw, pt_prow;
    uint32_t enc;
    int32_t ngrp;  // set by the launcher
    int32_t nrows, kmax;
    // > 0: giant steps j = 2l, 2l+1 of a launch sit at res + l * pair_cts cts (the LtStage result layout), so one
    // launch carries up to 4 giant steps and regenerates the baby keys once (K > 1: ciphertext c at c x the pair's steps inside it);
    // 0: all at res + (c G + j) cts (G <= 2)
    int32_t pair_cts;
    // ABI 20: non-null: baby 0 is x0 as stored (extended: Q rows 0..=top and the special rows, ct c at
    // x0 + c*ct_stride), a key-switched identity (the sparse -> dense switch of a raise folded into its CtS stage 0);
    // null: baby 0 = (P c0, P c1) of x
    const void* x0;
};
static_assert(sizeof(CtsArgs) == 200, "CtsArgs layout");

// ------------------------------------------------------------------------------------------------ EvalMod kernels
// Q rows [0, n) of K ciphertexts (row index == prime id), PolyRef layout.
// tensor: (c0, c1, d2) (= | +=) sum_{j < npairs} (a0 b0, a0 b1 + a1 b0, a1 b1); d2 written to part 1 of `d2`, and to
// coef (when non-null) at coef + c*coef_ct_stride + row*N. ABI 13: dbl doubles all three (c0, c1 after the +=).
struct TensorArgs {
    PolyRef out, d2, a0, b0, a1, b1;
    void* coef;
    uint64_t coef_ct_stride;
    const PrimeConst* pr;
    int32_t npairs, acc, n, K;
    int32_t dbl, acc_d2;   // acc_d2: d2 += the pairs' x1 y1 too (acc adds onto (c0, c1) only)
};
static_assert(sizeof(TensorArgs) == 192, "TensorArgs layout");

// tensor_y (ABI 19): tensor, then (c0, c1) +-= y * c[row] (Shoup companion cs; both parts of y, after the doubling;
// d2 unchanged). EvalMod's `x * y +- c t` before the relinearization (= tensor; ew_scale; ew_add, word for word).
struct TensorYArgs {
    TensorArgs t;
    PolyRef y;
    const void* c;
    const void* cs;
    int32_t sub, pad;
};
static_assert(sizeof(TensorYArgs) == 240, "TensorYArgs layout");
// tensor_sum (ABI 23): (c0, c1, d2) (= | +=) sum_{j < npairs} (a_j0 b_j0, a_j0 b_j1 + a_j1 b_j0, a_j1 b_j1) over up to
// PC_TSUM_MAX pairs passed by value (every operand with its own strides); acc as tensor's (acc & 2: d2 too). The
// caller bounds npairs: 2 npairs (max p - 1)^2 < 2^(2 BITS) (the lazy sum of the c1 term).
#define PC_TSUM_MAX 16
struct TensorSumArgs {
    PolyRef out, d2;
    PolyRef a[PC_TSUM_MAX], b[PC_TSUM_MAX];
    const PrimeConst* pr;
    int32_t npairs, acc, n, K;
};
static_assert(sizeof(TensorSumArgs) == 2 * 24 + 2 * PC_TSUM_MAX * 24 + 8 + 16, "TensorSumArgs layout");

// tensor_multi (ABI 24; 32 pairs since ABI 25): nout tensor sums in one launch, output o = sum_{j < npairs} a[o][j] * b[o][j] (c0, c1 into
// out[o], d2 into part 1 of d2[o]; acc as tensor_sum's). An operand equal to the previous output's at the same j (same
// PolyRef) is loaded once: outputs that share a query (or a corpus) read it once per launch. Bound as tensor_sum's.
// The struct is passed by value (kernel parameters up to 32764 bytes, CUDA 12.1+ on sm_70+).
#define PC_TMULTI_OUT 4
#define PC_TMULTI_PAIRS 32
struct TensorMultiArgs {
    PolyRef out[PC_TMULTI_OUT], d2[PC_TMULTI_OUT];
    PolyRef a[PC_TMULTI_OUT][PC_TMULTI_PAIRS], b[PC_TMULTI_OUT][PC_TMULTI_PAIRS];
    const PrimeConst* pr;
    int32_t nout, npairs, acc, n, K, pad;
};
static_assert(sizeof(TensorMultiArgs) == (2 * PC_TMULTI_OUT + 2 * PC_TMULTI_OUT * PC_TMULTI_PAIRS) * 24 + 8 + 24,
              "TensorMultiArgs layout");

// tensor_seeded (ABI 27): tensor_multi over seeded first operands that share their second ones, single ciphertexts:
// output o = sum_{j < npairs} a[o][j] * b[j] (c0, c1 into out[o], d2 into part 1 of d2[o]; acc as tensor_sum's). a[o][j]
// is a seeded ciphertext's c0, row r at r * N words (packed: r * PC_PACK_ROW_WORDS, PC_PACK_BITS bits per coefficient
// as one little-endian bit stream per row, coefficient i at bits [28 i, 28 i + 28)); its rows' 8-word seeds follow at
// a[o][j] + seed_off + 8 r, and its c1 word (row, slot) is drawn in the kernel (pc_core::keys::cts_expand: ChaCha12,
// w13 = 0, w14 = p, "CTSA", CTS_T_MAX attempts, the plain residue). Bound as tensor_sum's. u32 words only (-1 otherwise).
#define PC_PACK_BITS 28
#define PC_PACK_ROW_WORDS ((PC_N * PC_PACK_BITS + 31) / 32)
#define PC_TSEED_OUT 16
#define PC_TSEED_PAIRS 128
#define PC_TSEED_Q 4
#define PC_TSEED_QOUT 64
struct TensorSeededArgs {
    // ABI 28: up to PC_TSEED_QOUT outputs (nq sets x nout <= PC_TSEED_OUT first-operand groups)
    PolyRef out[PC_TSEED_QOUT], d2[PC_TSEED_QOUT];
    PolyRef b[PC_TSEED_PAIRS];
    const void* a[PC_TSEED_OUT][PC_TSEED_PAIRS];
    const PrimeConst* pr;
    uint64_t seed_off;
    int32_t nout, npairs, acc, n, packed, pad;
    // ABI 28: nq second-operand sets over the same first operands: set 0 is b, set q > 0 at bq[q - 1][j]
    // (b[j]'s strides); output q nout + o = sum_j a[o][j] * set q's j-th; nq nout <= PC_TSEED_QOUT
    const void* bq[PC_TSEED_Q - 1][PC_TSEED_PAIRS];
    // ABI 28: scheduling only. cout > 0: the first-operand groups in chunks of cout (a block: one chunk's outputs of
    // one tile), swords > 0: the ring in slices of swords words; blocks ordered tile < chunk < slice < row, so every
    // chunk of a slice reads the second operands' slice while it is still cached
    int32_t nq, cout, swords, qpad;
};
static_assert(sizeof(TensorSeededArgs) == (2 * PC_TSEED_QOUT + PC_TSEED_PAIRS) * 24 + PC_TSEED_OUT * PC_TSEED_PAIRS * 8 + 16 + 24
                  + (PC_TSEED_Q - 1) * PC_TSEED_PAIRS * 8 + 16,
              "TensorSeededArgs layout");

// md_epilogue: for parts 0, 1: dst = f (dst + (x - t) binv) [+ k on part 0]
struct MdEpiArgs {
    PolyRef dst, x, t;
    const void* binv;
    const void* binvs;
    const void* k;
    const PrimeConst* pr;
    int32_t dbl, n, K, pad;
};
static_assert(sizeof(MdEpiArgs) == 120, "MdEpiArgs layout");

// md_epilogue_to (ABI 7): dst = a +- (x - t) binv over Q rows [0, n), both parts (sub: minus); m.k / m.dbl unused.
// EvalMod's x +- conj(x) straight from the conjugation's ModDown.
struct MdEpiToArgs {
    MdEpiArgs m;
    PolyRef a;
    int32_t sub, pad;
};
static_assert(sizeof(MdEpiToArgs) == 152, "MdEpiToArgs layout");

// wsum: out = sum_{j < nsrc <= 8} w[j][row] * src_j (both parts), Shoup companions ws
struct WsumArgs {
    PolyRef out;
    PolyRef src[8];
    const void* w;
    const void* ws;
    const PrimeConst* pr;
    int32_t nsrc, rowstride, n, K;
};
static_assert(sizeof(WsumArgs) == 256, "WsumArgs layout");

// wsum_k (ABI 7): wsum, then part 0 += k[row] (raw per-row constant, reduced once if >= p; = wsum + add_const)
struct WsumKArgs {
    WsumArgs w;
    const void* k;
};
static_assert(sizeof(WsumKArgs) == 264, "WsumKArgs layout");

// wsum_multi (ABI 19): nout <= 3 weighted sums of one source list read once: out[m] = sum_{j < nsrc <= 8} w[m][j][row] *
// src_j (both parts; Shoup companions ws[m]) [+ k[m][row] on part 0, raw, reduced once if >= p] on rows [0, n[m]);
// blocks over rows [0, max n). Each output equals its own wsum / wsum_k word for word (zero weights add exact zeros).
struct WsumMultiArgs {
    PolyRef out[3];
    PolyRef src[8];
    const void* w[3];
    const void* ws[3];
    const void* k[3];
    const PrimeConst* pr;
    int32_t nout, nsrc, rowstride, K;
    int32_t n[3], nmax;
};
static_assert(sizeof(WsumMultiArgs) == 376, "WsumMultiArgs layout");

// add_const: part 0 += k[row];  mul_table: out = in * t[row][i] (both parts; general ModMul product)
struct AddConstArgs {
    PolyRef x;
    const void* k;
    const PrimeConst* pr;
    int32_t n, K;
};
static_assert(sizeof(AddConstArgs) == 48, "AddConstArgs layout");

struct MulTableArgs {
    PolyRef out, in;
    const void* t;
    const PrimeConst* pr;
    int32_t n, K;
};
static_assert(sizeof(MulTableArgs) == 72, "MulTableArgs layout");

// mul_add (ABI 11): out = y + m (sub = 0), y - m (1), m - y (2), m = in * t as mul_table (rows [0, n), both parts):
// a plaintext product and the add / sub that consumes it in one pass. out may alias y or in.
struct MulAddArgs {
    MulTableArgs m;
    PolyRef y;
    int32_t sub, pad;
};
static_assert(sizeof(MulAddArgs) == 104, "MulAddArgs layout");

// mul_add_n (ABI 18): out = y + sum_j x_j * t_j over nterm <= 8 terms (y.base null: no y), rows [0, n) of K
// ciphertexts, both parts, t_j as mul_table's: a chain of mult_pt_add's in one pass. lazy = 1: the products summed in
// the double word and reduced once (nterm (max p)^2 < 2^(2 BITS), the host's check), else each reduced. The same
// canonical words as the chain. out may alias y or any x_j (element-wise).
struct MulAddNArgs {
    PolyRef out, y;
    PolyRef x[8];
    const void* t[8];
    const PrimeConst* pr;
    int32_t n, K, nterm, lazy;
};
static_assert(sizeof(MulAddNArgs) == 328, "MulAddNArgs layout");

// ------------------------------------------------------------------------------------------------ rescale
// Composite one-pass rescale by the top ndrop (1 or 2) primes:
//   host: INTT the dropped tops of x; rescale_coef -> tmp (coefficient form); NTT the nrows rows of tmp;
//   rescale_combine: x_i = alpha_i x_i + tmp_i (NTT domain).
// With a = top, b = top - 1, lift(y, q) = centered y (y > q/2 -> y - q) mod q_i:
//   ndrop 2: y' = qinv_ab y_b + C_ab lift(y_a) mod q_b;  tmp_i = A_i lift(y_a) + B_i lift(y')
//   ndrop 1: tmp_i = A_i lift(y_a)
// ca, cb: a scalar folded in front (MulConst before the rescale) on the tops (1 = none).
// Host constants (OpenFHE): A_i = qinv_b qlql_a (ndrop 2) or qlql_a (ndrop 1), B_i = qlql_b, alpha_i = qinv_a qinv_b
// (ndrop 2) or qinv_a, qlql_x(i) = -q_x^-1 mod q_i, qinv_ab = q_a^-1 mod q_b, C_ab = qlql_a(b); qam/qbm = q_a, q_b mod q_i.
struct RescaleArgs {
    PolyRef x, tmp;
    const void* A;
    const void* B;
    const void* As;
    const void* Bs;
    const void* qam;
    const void* qbm;
    const PrimeConst* pr;
    uint64_t qinv_ab, C_ab, ca, cb;
    int32_t top, nrows, K, ndrop;
};
static_assert(sizeof(RescaleArgs) == 152, "RescaleArgs layout");

// rescale_fwd (ABI 14, ndrop 2): rescale_coef and the forward NTT of its rows in one pipeline, the correction never
// stored: rescale_prep writes the two sources of every coefficient into tmp rows top (y_a, scaled by ca) and top - 1
// (y'); the NTT's column pass generates tmp_i = A_i lift(y_a) + B_i lift(y') in registers. `ntt` is the forward NTT
// of the tmp rows (rprime = the row's prime id; the sources sit top - i and top - 1 - i rows above row i of the same
// polynomial), its epilogue included (MUL_ADD: the combine).
struct RescaleNttArgs {
    RescaleArgs rs;
    NttArgs ntt;
};
static_assert(sizeof(RescaleNttArgs) == 400, "RescaleNttArgs layout");

// conv_ntt (ABI 33): the inverse transforms of the sources, a base conversion or a rescale's correction, and the forward
// transforms of the targets in one launch (ntt_conv.cuh). njobs jobs of ns sources and nt targets each, job by job in
// both row lists: source i of job j is row j ns + i of `inv`, target t row j nt + t of `fwd` (its epilogue included).
//   kind 0: the conversion jobs[j] of `pool` (prescaled: `inv` carries the factors in es / ess), sources and targets in the
//           order of the row lists;
//           ns = nt = 0: jobs of different shapes (their records'), rs.ndrop and rs.nrows the largest nsrc and ntgt;
//   kind 1: the rescale `rs` (ndrop = ns; the sources are rows top - 1, top in either order; x, tmp, K, nrows unused).
// The coefficient rows (`inv`'s base, the conversion's destination, the rescale's tmp) are scratch: written or not, by
// path. Returns -2 when this path is not taken (nothing launched that the separate launches would not repeat).
struct ConvNttArgs {
    NttArgs inv, fwd;
    RescaleArgs rs;
    const BconvJob* jobs;
    const void* pool;
    int32_t kind, ns, nt, njobs;
};
static_assert(sizeof(ConvNttArgs) == 680, "ConvNttArgs layout");

struct RescaleCombineArgs {
    PolyRef x, tmp;
    const void* alpha;
    const void* alphas;
    const PrimeConst* pr;
    int32_t n, K;
};
static_assert(sizeof(RescaleCombineArgs) == 80, "RescaleCombineArgs layout");

// rescale_combine_to (ABI 7, EvalMod's out-of-place rescale): out_i = alpha_i x_i + tmp_i (x read only)
struct RescaleCombineToArgs {
    RescaleCombineArgs a;
    PolyRef out;
};
static_assert(sizeof(RescaleCombineToArgs) == 104, "RescaleCombineToArgs layout");

// ------------------------------------------------------------------------------------------------ automorphism
// out = sigma_k(in) in the bit-reversed evaluation order (gather): out[o] = in[automorph_slot(k, o)], where
// automorph_slot(k, o) = brev(((2 brev(o) + 1) k mod 2N) >> 1). With add: out[o] = in[slot] + add[o].
// Row set rs, K cts x nparts parts. out must not alias in.
struct AutomorphArgs {
    PolyRef out, in, add;
    RowSet rs;
    const PrimeConst* pr;
    uint32_t k;
    int32_t K, nparts, has_add;
};
static_assert(sizeof(AutomorphArgs) == 112, "AutomorphArgs layout");

// ------------------------------------------------------------------------------------------------ encode
// CKKS packed encode on the device (FIDESlib encodeOnDevice): slot j at zeta^(5^j) and its conjugate; radix-2 Stockham
// FFT (exp(-2 pi i ...)); c_k = Re(Y_k zeta^-k / N) * scale; split = max(0, ceil(log2 max|c|) - 61);
// m_k = llround(c_k / 2^split); out limb l (prime id l) = m_k * deg_factor[l] * 2^split mod p_l, COEFFICIENT form
// (NTT it with ntt_fwd). v: N/2 double2 (re, im) slots; scratch a, b: N double2; c: N double; cmax: one u64.
struct EncodeArgs {
    const void* v;
    void* a;
    void* b;
    void* c;
    unsigned long long* cmax;
    void* out;               // limb l at out + l*N
    const void* deg_factor;  // [limb] round(scale)^(deg-1) mod p_l (W words)
    const PrimeConst* pr;
    double scale;
    int32_t nl, pad;
};
static_assert(sizeof(EncodeArgs) == 80, "EncodeArgs layout");

// ------------------------------------------------------------------------------------------------ encrypt
// Secret-key encryption in the NTT domain, limb l (prime id l) at + l*N:
//   a = expander(seed, w13 = nonce, tag "ENCA" = 0x454e4341) per limb (the KskExpandArgs rule),
//   c0 = -a s + e + m (m optional), c1 = a (written when c1 != nullptr; otherwise regenerable from the seed).
struct EncryptArgs {
    void* c0;
    void* c1;
    const void* s;
    const void* e;
    const void* m;
    const uint32_t* seed;
    const PrimeConst* pr;
    uint32_t nonce;
    int32_t nl;
};
static_assert(sizeof(EncryptArgs) == 64, "EncryptArgs layout");

// ------------------------------------------------------------------------------------------------ keygen (ABI 2)
// One hybrid switching key (OpenFHE KeySwitchGenInternal relation), every stored digit d < ndig and slot m < nrows
// (prime id ids[m]) in one launch, eval form:
//   a = expander(seed, w13 = d, tag "KSKA") at prime ids[m] (the KskExpandArgs rule),
//   b = e[d][m] - a s_new[id] + (id < nq && digit_of[id] == d ? pmod[id] * s_old'[id] : 0), s_old' = s_old^2 when sq.
// s_new / s_old: [prime id][N]; e: [d][m][N]; pmod: by prime id with Shoup companions pmods.
// b written dense ([d][m][N] W words, bits = 0) or bit-packed (bits > 0, W = u32 only): slot m of digit d at
// b + (d*nrows + m)*row_words u32 words, value i at bits [i*bits, (i+1)*bits) of a little-endian u32 stream, the
// words from N*bits/32 to row_words zeroed (guard). a written dense when a != nullptr.
struct KskGenArgs {
    void* b;
    void* a;
    const void* e;
    const void* s_new;
    const void* s_old;
    const uint32_t* seed;
    const int32_t* ids;
    const int32_t* digit_of;  // prime id -> digit (Q ids)
    const void* pmod;
    const void* pmods;
    const PrimeConst* pr;
    uint64_t row_words;
    int32_t nrows, ndig, nq, bits, sq, pad;
};
static_assert(sizeof(KskGenArgs) == 120, "KskGenArgs layout");

// Packed key rows -> dense W rows: out[r][i] = value i of packed row r (in + r*row_words), r < nrows.
struct KskUnpackArgs {
    void* out;
    const uint32_t* in;
    uint64_t row_words;
    int32_t nrows, bits;
};
static_assert(sizeof(KskUnpackArgs) == 32, "KskUnpackArgs layout");

// ------------------------------------------------------------------------------------------------ bootstrap raise
// Composite ModRaise (FIDESlib compositeModRaise_), coefficient form: for rows t in [r0, r1) of K ciphertexts
// (nparts polynomials from part 0), x[t] = sum_{k < d} centred([x_k * qhatinv_k]_{q_k}) * qhat[k][t] mod q_t, the
// sources x_k = rows 0..d-1 of the same polynomial (each Garner term centred on its own prime; not written).
struct ModRaiseArgs {
    void* x;
    const PrimeConst* pr;
    uint64_t ct_stride, part_stride;
    uint64_t qhatinv[4];
    uint64_t qhat[4][64];
    int32_t K, d, r0, r1, nparts, pad;
};
static_assert(sizeof(ModRaiseArgs) == 2136, "ModRaiseArgs layout");

// Exact small-integer scaling (FIDESlib smallIntDivRound_, u32 chains): per coefficient, Garner from the k source
// rows, centre against Q_k/2, optionally q = round(x * R / 2^192) (R = round(2^192 / D)), reduce modulo every output
// row orow[o] (prime ids, (2^32)^w mod p in pow32[o]), restore the sign. Tables built on the host (bts/raise.rs).
#define PC_SI_MAXK 4
#define PC_SI_MAXW 8
#define PC_SI_MAXR 8
#define PC_SI_SHIFT 192
#define PC_SI_MAXOUT 64
struct SmallIntTab {
    int32_t k, nout, nw, nr, divide, pad;
    uint32_t q[PC_SI_MAXK];
    uint32_t qinv[PC_SI_MAXK][PC_SI_MAXK];  // qinv[i][j] = q_j^-1 mod q_i, j < i
    uint32_t Qk[PC_SI_MAXW], Qkh[PC_SI_MAXW];
    uint32_t R[PC_SI_MAXR];
    int32_t orow[PC_SI_MAXOUT];
    uint32_t pow32[PC_SI_MAXOUT][PC_SI_MAXW + PC_SI_MAXR];
};
static_assert(sizeof(SmallIntTab) == 4552, "SmallIntTab layout");
// source row i of (c, part) at src + c*src_ct_stride + part*src_part_stride + i*N; output row orow[o] of (c, part)
// at out + c*ct_stride + part*part_stride + orow[o]*N.
struct SmallIntArgs {
    const void* src;
    void* out;
    const SmallIntTab* tab;
    const PrimeConst* pr;
    uint64_t src_ct_stride, src_part_stride, ct_stride, part_stride;
    int32_t K, nparts;
};
static_assert(sizeof(SmallIntArgs) == 72, "SmallIntArgs layout");

// ------------------------------------------------------------------------------------------------ spru (ABI 3)
// SPRU extraction (FIDESlib Spru.cu): for each of k ciphertexts (rows of ct c at + c*ct_stride), the coefficient rows
// of prime ids 0 and 1 (c0 / c1 at + l*N, coefficient form) give, per key index i < N and component a < n, the value
// v = [c1 * X^-i]_(a N/n) (+ c0_(a N/n) for i = 0) mod q0 = p0 p1 (CRT with inv = p0^-1 mod p1) and
//   value delta * exp(i pi 2 v / q0) of slot k' h n + b n + a of encoding u = (i mod B) / sub (b = i / B,
//   k' = (i mod B) mod sub, sub = B / (2n), B = N / h), written as the N-point FFT input of that encoding:
//   out[c][u][(t-1)/2] = value, out[c][u][(2N-t-1)/2] = conj value, t = 5^slot mod 2N. out holds k * 2n * N double2.
struct SpruExtractArgs {
    const void* c0;
    const void* c1;
    void* out;
    uint64_t p0, p1, inv;
    double delta;
    uint64_t ct_stride;
    int32_t h, n, B, k;
};
static_assert(sizeof(SpruExtractArgs) == 80, "SpruExtractArgs layout");
// Batched forward Stockham pass of size-N complex transforms (encoding e at in/out + e*N double2), half-size Ns, twiddle
// table tw[m] = exp(-i pi m / (N/2)).
struct SpruFftArgs {
    const void* in;
    void* out;
    const void* tw;
    int32_t ns, batch;
};
static_assert(sizeof(SpruFftArgs) == 32, "SpruFftArgs layout");
// Coefficients of `batch` FFT outputs y (e at + e*N double2): m_k = round(Re(y_k zt_k / N) scale), zt[k] = exp(-i pi k/N),
// reduced into limbs l < nl (prime ids 0..nl) at out + e*out_stride + l*N (coefficient form).
struct SpruScatterArgs {
    const void* y;
    void* out;
    const void* zt;
    const PrimeConst* pr;
    double scale;
    int32_t nl, batch;
    uint64_t out_stride;
};
static_assert(sizeof(SpruScatterArgs) == 56, "SpruScatterArgs layout");
// ------------------------------------------------------------------------------------------------ seeded keys (ABI 4)
// A set of switching keys read straight from their stored form: `a` regenerated in-kernel from each key's
// KSKA seed (the KskExpandArgs rule: w13 = digit, prime of the row's id), `b` read from its storage, dense W rows or
// 28-bit-style packed u32 rows (KskGenArgs bit order, guard word), in the key's slot order: digit d, slot m at row
// d*srows + m; Q prime id t <= q_top at slot t, special prime id nq + j at slot q_top + 1 + j (KskShape::slot_of).

// cts_fused with the baby keys read through KeyTab (`cts.kb` unused; `cts.ka` only for digits >= key.nregen).
struct CtsRegenArgs {
    CtsArgs cts;
    KeyTab key;
};
static_assert(sizeof(CtsRegenArgs) == 240, "CtsRegenArgs layout");

// ks_dot (K <= 4 ciphertexts x R keys, automorphism, c0 modes) with the keys read through KeyTab (`ks.kb` unused;
// `ks.ka` / `ks.key_digit_stride` only for digits >= key.nregen); at K = 1 (u32) on warp-sized row segments, 8 slots
// per lane and one ChaCha block per thread (ks_dot_seg), else 4 consecutive slots per thread (cooperative ChaCha at
// u32).
struct KsKeyArgs {
    KsArgs ks;
    KeyTab key;
};
static_assert(sizeof(KsKeyArgs) == 216, "KsKeyArgs layout");

// ks_steps (ABI 34): a key switch in launches that each end where the next one's blocks begin (PC_TUNE_KS_STEPS). `steps`:
//   FIRST, SLAB, LAST (any of them, in this order) of the conversion `c`: its sources' first inverse pass; everything between
//     that and its targets' last forward pass; that last pass, the epilogue included. All three = conv_ntt's words.
//   MIDDLE: the inner product `ks` (one ciphertext, one key: dense, KEY_STORED's row order, key.kb null = the full layout) of
//     digits that `c`'s SLAB left without their LAST. MD: its special rows leave as `md`'s FIRST would leave them (in
//     place: `md`'s rows are the output's special rows, both parts).
//   COLS, ICOLS (each alone; PC_TUNE_KS_MID): the first pass of `c.fwd` in place, the last pass of `c.inv` in place: what a MIDDLE
//     without SLAB beside it has before and after it. The conversions are then launches of their own.
//   COL (with FIRST, SLAB, LAST): SLAB is ks_cols.cuh's launch, any epilogue but 4. TILE (with COL, and on the MIDDLE between two
//     such): the rows between the launches lie four by four, as ks_cols.cuh describes. Neither changes a word of the results.
//   tops > 0 (MIDDLE | MD, no c0 mode, no automorphism): Q rows from tops - 1 on get P ks.c0 on both parts (the parts of c0 as far
//     apart as the outputs'), part 0 also md.ex[row - tops + 1] (null: 0), and leave as the special rows do.
//   ASK: launch nothing, 0 = the steps named would run.
// The rows between two steps hold words only the next step reads (the host mirror's differ). -2: not taken, nothing launched.
constexpr int32_t KS_STEP_FIRST = 1, KS_STEP_SLAB = 2, KS_STEP_LAST = 4, KS_STEP_MIDDLE = 8, KS_STEP_MD = 16, KS_STEP_ASK = 32, KS_STEP_COLS = 64, KS_STEP_ICOLS = 128, KS_STEP_COL = 256, KS_STEP_TILE = 512;
struct KsStepsArgs {
    ConvNttArgs c;
    KsKeyArgs ks;
    NttArgs md;
    int32_t steps, tops;
};
static_assert(sizeof(KsStepsArgs) == 680 + 216 + 248 + 8, "KsStepsArgs layout");

// Key switches of n different polynomials, each under its own key and automorphism, summed into one extended ciphertext
// (ABI 32; u32 words, one digit per polynomial): out = sum_{r < n} sigma_r(x_r (b_r, a_r) + P c0_r on Q rows) (+ out with
// acc). x_r on a Q row (all of them in digit 0) = pair[r].c1's row, on a special row = modup + r mu_stride + t N.
#define PC_PAIRS_MAX 16
struct KsPair {
    const void* c1;
    const void* c0;
    const void* kb;        // the key's `b` as KsPairsArgs::key describes it
    const void* ka;        // its `a`, laid out as `b` (key.nregen == KEY_STORED), else unused
    const uint32_t* seed;  // 8-word KSKA seed (any other key.nregen: `a` regenerated)
    uint32_t autok;
    int32_t q_top;  // KeyTab::q_top of this key (keys banded at different limbs sum in one launch)
};
struct KsPairsArgs {
    KsPair pair[PC_PAIRS_MAX];
    const void* modup;
    void* out0;
    void* out1;
    const uint32_t* rows;
    const void* pmod;
    const void* pmods;
    const PrimeConst* pr;
    uint64_t mu_stride;
    KeyTab key;    // the keys' common stored form (kb, seed, q_top and srows unused: per pair, one digit)
    int32_t n, nq, nrows, acc;
    int32_t every;  // products a 64-bit sum takes between two reductions (every (p - 1)^2 + p <= 2^64)
    int32_t pad;
};
static_assert(sizeof(KsPairsArgs) == 48 * PC_PAIRS_MAX + 128, "KsPairsArgs layout");

// ------------------------------------------------------------------------------------------------ pcmm (ABI 5)
// PCMM at the StC-first split (FIDESlib Pcmm.cu): one launcher, op-coded. Buffers are u32 residues
// unless stated; "staging" = W words [part][4][N] (part 0 = c1 "a", part 1 = c0 "b"); primes p[] are q0, q1, P (key
// ops) or the chain's q0..q3 (in_rescale), mu[i] = floor(2^64 / p[i]); n = ring degree of the op (N or N1 = N/16).
//   GATHER     x = staging (W) <- ct member i0 (PolyRef ct), rows 0..i4-1 of both parts (i4: the split's limbs, 3
//              or 4; 0 = 4)
//   SCATTER    ct member i0 rows 0..i4-1 <- y = staging (W)
//   IN_RESCALE y = staging (W, coefficient form) -> x [part][2][N]: exact rescale by p[3] then p[2] (i4 = 3: by p[2])
//              (c[0..3) = p[3]^-1 mod p[0..3), c[3..5) = p[2]^-1 mod p[0], p[1])
//   LIFT       y = f [2][N] -> x = staging part [4][N] (W): limb i < 2 = f[i] c[i] mod p[i], limbs 2..i4-1 = 0
//   KS_DIGITS  y = x [2][count][n] -> x = D [2][3][count][n] = centered(x[j] c[j] mod p[j]) mod p[pi]
//   KS_MAC     y = D [2][3][i0 i1][n], z = keys [i1][2][3][2][n] -> x = acc [2][3][i0][n] (outs i0, nl i1)
//   MOD_DOWN   y = acc -> x = [2][2][i0][n]: (acc_i - centered(acc_P)) c[i] mod p[i]   (c = P^-1 mod q_i)
//   ADD        x += y over count primes x i0 words (prime of word k = k / i0)
//   NTT, INTT  x = count polys of n in place, prime of poly k = (k / i0) % 3; tw = [3][n] twiddles (psi^brev /
//              psi^-brev); INTT scales by c[prime] = n^-1. n a multiple of 4096. z = tw's Shoup companions or null
//              (PC_TUNE_PCMM, mmfast.cuh NttF)
//   MLWE_A     y = ka [3][N] -> x = A [2][i0 rows][N1] at row offset i1 (count = NCH rows, R = i2, NP = i3)
//   MLWE_B     y = b [3][N] -> x = Bm [2][i0][NP]
//   DIGITS     y = X [2][i0 rows][i1 cols] -> x = int8 d[4][2 i1][i0] (balanced base-256 digits of centered X;
//              K-contiguous: the GEMM's A stored k x m column-major)
//   RECOMBINE  y = G int32 [i4][i0][2 i3] -> x = Y [2][i2 rows][i3 cols] at row offset i1 (Horner in 256)
//   PACK_C     y = Ap [2][i0][N1] -> x = C [2][count = NCH][N1] at row offset i1 (R = i2, NP = i3)
//   ADD_BPK    x = pb [2][16][N1] += y = Bp [2][i0][NP] rows at offset i1 (R = i2, NP = i3)
//   COMPOSE    y = px [2][16][N1] -> x = RX [2][N]
//   KS_FWD     KS_DIGITS + NTT + KS_MAC at n = 4096: y = x [2][i0 i1][n], z = keys, tw = [3][n] twiddles with their companions
//              behind them, c as KS_DIGITS -> x = partial sums [ceil(i1 / i2)][2][3][i0][n] (i2 pieces a block)
//   KS_INV     y = i1 partial sums of count polys each -> x = the INTT of their sum (other fields as INTT)
//   DIGITS7    y as DIGITS -> x = int8 d[7][i1][i0]: balanced digits of X mod p[0] p[1] <= 2^56 (c[0] = p[0]^-1 mod p[1])
//   RECOMBINE7 y = G int32 [i0][i4][i3] (exponent planes inside a row) -> x as RECOMBINE
enum PcmmOp : int32_t {
    PCMM_GATHER = 0,
    PCMM_SCATTER = 1,
    PCMM_IN_RESCALE = 2,
    PCMM_LIFT = 3,
    PCMM_KS_DIGITS = 4,
    PCMM_KS_MAC = 5,
    PCMM_MOD_DOWN = 6,
    PCMM_ADD = 7,
    PCMM_NTT = 8,
    PCMM_INTT = 9,
    PCMM_MLWE_A = 10,
    PCMM_MLWE_B = 11,
    PCMM_DIGITS = 12,
    PCMM_RECOMBINE = 13,
    PCMM_PACK_C = 14,
    PCMM_ADD_BPK = 15,
    PCMM_COMPOSE = 16,
    PCMM_KS_FWD = 17,
    PCMM_KS_INV = 18,
    PCMM_DIGITS7 = 19,
    PCMM_RECOMBINE7 = 20,
};
struct PcmmArgs {
    int32_t op, n, count, i0, i1, i2, i3, i4;
    void* x;
    const void* y;
    const void* z;
    const void* tw;
    PolyRef ct;
    uint32_t p[4];
    uint64_t mu[4];
    uint32_t c[8];
};
static_assert(sizeof(PcmmArgs) == 168, "PcmmArgs layout");

// ------------------------------------------------------------------------------------------------ ccmm (ABI 6)
// CCMM (FIDESlib Ccmm.cu, CKL ePrint 2025/1957): one launcher, op-coded. Buffers are u32 residues unless
// stated; primes p[0..4) = q0..q3 (the chain's limbs 0..3), p[4] = P, mu[i] = floor(2^64 / p[i]). Shapes (constants
// of the kernels): NB = N = 2^16, NS = 2^13, D = 128, KY = 64, NBIG = 16, NQ = 4, NP = 5. "Staging" = W words
// [slot][part][4][NB] (part 0 = c0 = b, part 1 = c1 = a); "columns" X = [part][prime < 4][col < 128][NS].
//   GATHER       x = staging slot i1 <- ct member i0 (PolyRef ct), limbs 0..3 of both parts
//   SCATTER      ct member i0 limbs 0..3 <- y = staging slot i1
//   NTT, INTT    x = count polys of n in place (64 <= n <= 2^16, powers of two), prime of poly k = (k / i0) % i1;
//                tw = [prime][n] (psi^brev / psi^-brev, the NttTab order); INTT scales by c[prime] = n^-1; z = tw's
//                Shoup companions or null (PC_TUNE_CCMM, mmfast.cuh NttF)
//   KS_DIGITS    source y (i4 = 1: W words, else u32), digit j of poly q at y + j s[0] + q s[1] -> x = Dg
//                [4][5][count][n] = centered(src c[j] mod p[j]) mod p[pi]   (c[0..4) = (Q / q_j)^-1 mod q_j)
//   KS_MAC       y = Dg, z = keys [4][5][2][n] (+ q s[0] for poly q; s[0] = 0: one key) -> x = acc [2][5][count][n]
//   MOD_DOWN     y = acc -> x = res [2][4][count][n]: (acc_i - centered(acc_P)) c[i] mod p[i]   (c = P^-1 mod q_i)
//   RING_IN      y = staging (W, coefficient form, cnt slots), z = res of the fwd switch [2][4][cnt][NB] -> x = X:
//                X[0][i][8c + j][z] = c0[c - i0][i][j + 8z] + res[1][i][c - i0][j + 8z], X[1][i][8c + j][z] =
//                res[0][i][c - i0][j + 8z], for the matrix's ciphertexts c = i0 .. i0 + cnt (cnt = i1, 0: all 16)
//   COMPOSE_A    y = X -> x = bigA [4][cnt][NB]: bigA[i][c - i0][j + 8z] = X[1][i][8c + j][z] (c, i0, cnt as RING_IN)
//   RING_OUT     y = X, z = res of the back switch [2][4][cnt][NB] -> x = staging (W, cnt slots, coefficient form):
//                part 0 = X[0] composed + res[1], part 1 = res[0] (slot c - i0 <- ciphertext c, as RING_IN)
//   MONO         y -> x: column col times X^(i0 col) (negacyclic, NS), over [2][4][D][NS]
//   BITREV       y -> x: column col <- column brev7(col)
//   TWEAK        y -> x: one radix-2 level of CKL Alg. 2 (h = i0, kk = i1, sgn = i2)
//   SCRAMBLE     y -> x: x[t][pos(u h_t)] = +-y[tstar[t]][u] c[prime]  (z = int32 tstar[128], c = D^-1 mod q_i)
//   KS_APPLY     x = X [2][4][s[0] words per prime]: b += res[1], a = res[0] (y = res [2][4][s[0]])
//   ADD          x += y over 4 primes x s[0] words
//   GATHER_U     y = X -> x = E [2][4][D col][D i][KY u] = X[..][col][i + D u]
//   DIGITS       y = E (one matrix), prime i0 -> x = int8 d[4][KY u][2D r][D t] = balanced base-256 digit of
//                centered E[r / D][i0][t][r % D][u] (K-contiguous: both GEMM operands of the col-TN layout)
//   RECOMBINE    y = G int32 [7][KY][2D][2D] -> x = Cn [4][2D r][2D c][KY] at prime i0 (Horner in 256), rows
//                r = i1 .. i1 + i2 (i2 = 0: all 2D)
//   SCATTER_ROWS y = Cn -> x = X: X[part][i][j][ii + D u] = Cn[i][i0 + j][part D + ii][u]
enum CcmmOp : int32_t {
    CCMM_GATHER = 0,
    CCMM_SCATTER = 1,
    CCMM_NTT = 2,
    CCMM_INTT = 3,
    CCMM_KS_DIGITS = 4,
    CCMM_KS_MAC = 5,
    CCMM_MOD_DOWN = 6,
    CCMM_RING_IN = 7,
    CCMM_COMPOSE_A = 8,
    CCMM_RING_OUT = 9,
    CCMM_MONO = 10,
    CCMM_BITREV = 11,
    CCMM_TWEAK = 12,
    CCMM_SCRAMBLE = 13,
    CCMM_KS_APPLY = 14,
    CCMM_ADD = 15,
    CCMM_GATHER_U = 16,
    CCMM_DIGITS = 17,
    CCMM_RECOMBINE = 18,
    CCMM_SCATTER_ROWS = 19,
};
struct CcmmArgs {
    int32_t op, n, count, i0, i1, i2, i3, i4;
    void* x;
    const void* y;
    const void* z;
    const void* tw;
    PolyRef ct;
    uint32_t p[8];
    uint64_t mu[8];
    uint32_t c[16];
    int64_t s[4];
};
static_assert(sizeof(CcmmArgs) == 280, "CcmmArgs layout");

// ------------------------------------------------------------------------------------------------ small_int1 (ABI 8)
// The exact post-raise scaling from ONE source prime (composite degree 1: the n64 chain; any word). Per
// coefficient of rows [0, nrows) of K ciphertexts (nparts polynomials from part 0, coefficient form): x = row 0
// centred against q0 (|x| <= q0/2), q = round(|x| mc / 2^sh) (half up; c = mc 2^-sh is the double's mantissa and
// exponent, so the product is exact), row t := sign(x) q mod q_t. In place: row 0 is read before any row is written.
// The host guarantees 1 <= sh <= 127 and q < 2^64 (bts/raise.rs RaisePlan::new).
struct SmallInt1Args {
    void* x;
    const PrimeConst* pr;
    uint64_t ct_stride, part_stride;
    uint64_t mc;
    int32_t sh, nrows, K, nparts;
};
static_assert(sizeof(SmallInt1Args) == 56, "SmallInt1Args layout");

// ------------------------------------------------------------------------------------------------ coeff_sum (ABI 9)
// Streamed-weight inner sum (coeffrows.cuh): out (+)= sum_{r < n} ct[r] * pt_r over Q limbs 0..L-1 (prime
// id = limb), pt_r[k] = round(rows[r][k] * scale) (half to even, |.| clamped at 2^62 past the int64 range and counted
// in *overflow when non-null) mod p, NTT'd. `ct[r]`, `out`: part 0 row 0 of a ciphertext buffer, part 1 at
// +part_stride words, row l at +l*N. `rows[r]`: N float32 coefficients (device memory, 16-byte aligned). `scratch`:
// n*L*N words, then n*N int64 (the rounded coefficients of the two-pass path, L >= 3). accumulate != 0 adds onto out
// (a sum longer than PC_COEFF_MAXT runs in chunks). n in [1, MAXT], L in [1, MAXL]. `pad`: bit 0 = the one-pass
// rounding at every L; bits 1-2 = 1 + log2 of the warps per segment of the products' pass (1, 2 or 4 warps; 0 = by
// the term count); bits 3-4 (ABI 31) = limbs per block of the two-pass column passes (0, 1, 2, 3 = 1, 2, 3, 6). Every
// pad gives the same words.
// ABI 31: m in [2, MAXM] = m sums over the same n terms in one launch (each term ciphertext read once for all of
// them): rows[k n + r] is sum k's row of term r (n m <= MAXT), sum k lands on outs[k] (`out` unused); the scratch
// holds n m rows. m = 0 or 1: the one sum onto `out`. The same words as one launch per sum.
// ABI 32: pad bit 6 (PC_COEFF_STORE) = no sum: the n m expanded rows (round, NTT: the words the products take) stored
// to ct[q] (16-byte aligned, W [L][N] each; `out`, `outs` unused); pad bit 5 (PC_COEFF_NTT) = rows[q] are such stored
// rows (W [L][N], 16-byte aligned, at least L limbs) instead of float32 coefficients: the sum without the expansion
// (`scratch` unused), the same words as the expanding launch over the rows they were stored from. Not both. Pad bit 7
// (PC_COEFF_PACKED, with one of them; u32 words, every prime of the L limbs below 2^PC_PACK_BITS): the stored rows
// packed as the seeded c0 rows (PC_PACK_BITS bits a coefficient, one bit stream per limb, limb l at l *
// PC_PACK_ROW_WORDS words; 4-byte aligned).
#define PC_COEFF_NTT 32
#define PC_COEFF_STORE 64
#define PC_COEFF_PACKED 128
#define PC_COEFF_MAXT 32
#define PC_COEFF_MAXL 64
#define PC_COEFF_MAXM 4
struct CoeffArgs {
    void* scratch;
    void* out;
    const void* fw;
    const void* fws;
    const PrimeConst* pr;
    unsigned long long* overflow;
    uint64_t part_stride;
    double scale;
    int32_t n, L, accumulate, pad;
    const float* rows[PC_COEFF_MAXT];
    const void* ct[PC_COEFF_MAXT];
    void* outs[PC_COEFF_MAXM];
    int32_t m, lazy;  // lazy (ABI 36): as NttArgs.lazy (0 = the reduced butterflies)
};
static_assert(sizeof(CoeffArgs) == 88 + 16 * PC_COEFF_MAXT + 8 * PC_COEFF_MAXM, "CoeffArgs layout");

// ABI 31 (coeffmany.cuh): m weight sums over the same n term ciphertexts in one launch, each the words of its CoeffArgs
// launch: outs[k] (+)= sum_{r < n} ct[r] * pt(rows[k n + r]); n <= MAXT, n m <= MAXR, the scratch holds n m L N words.
//   op SUM: rows[i] float32 coefficients;
//   op EXPAND: no sum: the expansion of rows[i] (n <= MAXR of them, m = 1) onto outs[i], L N canonical NTT words each;
//   op DOT: rows[i] what EXPAND wrote at the same L and scale (no scratch, no transform);
//   op PIPE: SUM by a caller whose consecutive launches never share a scratch: the passes of neighbouring launches overlap.
// Bit 0 of a stored row's address (EXPAND outs[i], DOT rows[i]; the words themselves are aligned): a row that keeps the first
// N / 2 words of each limb, L N / 2 in all. For coefficients with a[N - i] = -a[i] and a[N / 2] = 0 (real slot values), whose
// polynomial is unchanged by X -> 1 / X: word N - 1 - i of its transform equals word i.
// EXPAND and DOT need u32 words and lazy > 0 (every prime below 2^30); -3 otherwise.
#define PC_COEFF_MAXR 64
#define PC_COEFF_SUM 0
#define PC_COEFF_EXPAND 1
#define PC_COEFF_DOT 2
#define PC_COEFF_PIPE 3
#define PC_COEFF_HALF 1  // the address bit of a half row
struct CoeffManyArgs {
    void* scratch;
    const void* fw;
    const void* fws;
    const PrimeConst* pr;
    unsigned long long* overflow;
    uint64_t part_stride;
    double scale;
    int32_t n, m, L, accumulate, lazy, op;
    const void* rows[PC_COEFF_MAXR];
    const void* ct[PC_COEFF_MAXT];
    void* outs[PC_COEFF_MAXR];
};
static_assert(sizeof(CoeffManyArgs) == 80 + 16 * PC_COEFF_MAXR + 8 * PC_COEFF_MAXT, "CoeffManyArgs layout");

// ------------------------------------------------------------------------------------------------ tfhe (ABI 22)
// CKKS <-> TFHE scheme switching (pc-tfhe is the bit-exact host reference). One launcher, op-coded. Blind rotation
// runs over the GLWE ring of degree n (power of two, <= 2048) at the bootstrapping prime q < 2^62 (u64, Shoup products):
//   PBS_MS       y = u32 LWEs [count][i1 + 1] mod c[0] (a, then b) -> x = u32 [count][i1 + 1] in [0, 2n):
//                round(v 2n / c[0]) = (v m + 2^63) >> 64 mod 2n  (m = floor(2^64 2n / c[0]))
//   PBS_INIT     y = test vector u64 [n], z = PBS_MS output -> x = acc u64 [count][2][n]: X^-b~ tv, 0; i0 bit 0: y an
//                encrypted accumulator [2 part][2 prime][nu n] (both parts rotated), bit 1: one per LWE ([count][..])
//   PBS_STEP     key i0 of i1: acc += GGSW_i0 [x] (acc X^-a~_i0 - acc); y = bsk u64 [i1][2 c][l][2 part][n] (NTT form),
//                w = its Shoup companions, z = PBS_MS output, tw = [psi n | ipsi n], tws = their Shoup companions;
//                gadget: c[0] = base log, c[1] = levels, m = floor(2^(64 + levels base) / q); c[2] = n^-1, c[3] its Shoup
//   PBS_ROTATE   PBS_STEP for every key 0 .. i1 in one launch (the accumulator stays in shared memory)
//   PBS_EXTRACT  y = acc -> x = u32 LWEs [count][n + 1] mod c[1]: sample extract of coefficient 0, b + c[0] (offset),
//                then round(v c[1] / q) = (v m + 2^63) >> 64 mod c[1]  (m = floor(2^64 c[1] / q))
//   c[4] (PBS_MS: k, 0 = 1): k interleaved LUTs (many-LUT), the switch to 2 nu n / k times k; (PBS_EXTRACT: j) the
//                coefficient extracted (LUT j)
//   c[5] = nu (PBS_MS, PBS_INIT, PBS_ROTATE, PBS_KEYBUNDLE, PBS_EXTRACT; 0 = 1): the extended rotation in R_(nu n),
//                acc [count][nu][2 part][2 prime][n] (component i: the coefficients nu j + i), the test vector nu n
//                words, the mod switch to 2 nu n, the extraction from component 0; nu = 2 only (the batch path, or the
//                bundles A, B of PBS_KEYBUNDLE on four-block clusters up to 46 LWEs)
//   KS_DIGITS    y = u32 LWEs [count][i1 + 1] mod q -> x = int8 [count][i1 levels]: the balanced digits (base 2^c[0],
//                c[1] levels, approximate, m = floor(2^(64 + levels base) / q)) of a_i at i levels + t
//   LWE_LIN      x = u32 LWEs [count][i1 + 1] mod q: c[0] y[w[2 k]] + c[1] z[w[2 k + 1]] (w = int32 index pairs, -1:
//                the term is 0; y, z [..][i1 + 1]; c[0], c[1] < q), + c[2] on b: the native chains' differences, sums and
//                constants
//   PACK_DIGITS  the packing key switch (pc-tfhe pack.rs), n = the GLWE degree (2048): y = u32 LWEs [rows][i1 + 1]
//                mod c[0] (q_in) under the binary key, z = int32 placements [count][2] (row, position < n), w = int32
//                weights [count] (null: 1) -> x = int32 D [i1 levels][n] += w d_t(lift(a_i)) at the position (atomic;
//                the caller zeroes), then u64 Bacc [2 prime][n] (from x + i1 levels n words) += w lift(b) mod q_p;
//                lift(v) = round(v Q / q_in), Q = c[1]; gadget base 2^c[2], c[3] levels, m (approximate over Q);
//                c[6] = q_a | q_b << 32; sum |w| 2^(base - 1) < 2^31 per word
//   PACK_MAC     y = D, z = the packing key u32 [count][2 prime][2 part][n] (NTT form), tw = u64 [2 prime][psi n |
//                Shoup n] -> x = u64 [2 prime][2 part][n] += sum_r NTT(D_r) K_r mod q_p (atomic; the caller zeroes);
//                i0 = rows per block (<= 4096)
//   PACK_FIN     y = PACK_MAC's sums, z = Bacc, tw = u64 [2 prime][ipsi n | Shoup n], c[2 + 2 p] = n^-1 mod q_p, its
//                Shoup -> x = u32 [2 part][2 prime][n]: INTT, + Bacc on part 0 (PBS_INIT's encrypted accumulator)
//   The packing by rows (a placement whose rows are few: D_r = sum_e d_(e, r) P_e(X), P_e = sum of the row's
//   placements w X^pos, so sum_r NTT(D_r) K_r = sum_e NTT(P_e) (sum_r d_(e, r) K_r): no NTT per key row):
//   PACK_RBASIS  y = int32 P [count][n] (the rows' placement polynomials), tw = u64 [2 prime][psi n | Shoup n], c[6]
//                -> x = u64 [count][2 prime][n] = NTT(P_e mod q_p)
//   PACK_RDIG    y = u32 LWEs [..][i1 + 1] mod c[0] under the binary key, z = int32 [count] (the LWE of row m) ->
//                x = int32 [count][i1 levels] the gadget digits of lift(a_i) (as PACK_DIGITS), w = u64 [count]
//                lift(b) (mod Q = c[1])
//   PACK_RMAC    y = PACK_RDIG's digits, z = the packing key [i1 levels][2 prime][2 part][n] (i1 levels = c[4]) -> x =
//                u64 V [count][2 prime][2 part][n] += sum_r d_(m, r) K_r mod q_p (atomic; the caller zeroes); i0 =
//                key rows per block (<= 512)
//   PACK_RFIN    y = V, z = NTT(P) [i0][2 prime][n], w = PACK_RDIG's bodies, tws = int32 P [i0][n]; count = the
//                accumulators (row m = a i0 + e) -> x = u32 [count][2 part][2 prime][n]: INTT(sum_e NTT(P_e) V_(a, e)),
//                + sum_e lift(b_(a, e)) P_e on part 0; c[2..6) n^-1 and Shoups, c[6]
//   KS_RECOMBINE y = int32 GEMM planes [c[2]][i2 + 1][count] (plane p, output column o, LWE row), z = the input LWEs
//                (i1 + 1 words each) -> x = u32 LWEs [count][i2 + 1]: sum_p 256^p G_p (+ the input b on column i2) mod q
//   KS_REGEN     the planes' sums against a key with seeded masks: y = KS_DIGITS' int8 [count][K = c[3]], z = the
//                key's bodies u32 [K] (column i2) -> x = int32 G [4][i2 + 1][c[0] >= count] (plane stride c[1]; the
//                launcher zeroes it) = sum_k D[b][k] byte_u(W(k, o)), W(k, o < i2) = mask_expand(seed c[4..8) (two words
//                each, low first), tag c[2], lane o, q, k, K) mod q < 2^32; i0 >= 1 slices of k, i3 = row tiles per warp
// The bridge to the CKKS split (ring N = n = 2^16, u32 residues, products by a 64-bit Barrett step, mu = c[7] =
// floor(2^64 / q); NTTs run on the pcmm launcher's NTT op with pc-tfhe's tables):
//   RESCALE_P1   y = [2 part][2 limb][n] mod (q, c[1]) -> x = [2 part][n] mod q: (x_0 - centered(x_1)) c[0] (c[0] = p1^-1)
//                c[2] != 0: x times the integer (c[2] mod q, c[3] mod c[1]; c[4] = mu(c[1])) first
//   RS_DIGITS    y = c1 [n] -> x = [levels][n]: the approximate digits (base 2^c[0], c[1] levels, m) mod q
//   MAC          y = [count][n], z = keys [count][i1][n] (NTT form) -> x = [i1][n] = sum_t y_t z_t,o mod q
//   RS_EXTRACT   y = [2 part][n] (c0, c1 under s'(X^i2), coefficient form), z = int32 positions [count] ->
//                x = u32 LWEs [count][i1 + 1]: a_k = +-c1[j - i2 k mod n], b = c0[j]
//   REPACK_DIGITS y = PBS outputs [count][i1 + 1] mod q, w = int32 [n] position -> output row (-1: none), chunk
//                k0 = i0, i3 keys -> x = [2 limb][i3][levels][n]: the exact digits (base 2^c[0], c[1] levels) of
//                a_(row, k0 + kk) at their positions, mod the limb prime (q, c[4])
//   REPACK_MAC   y = REPACK_DIGITS (NTT form), z = keys of the chunk [i3][levels][2 limb][2 part][n] -> x = acc
//                [2 part][2 limb][n] += sum; c[4] = p1, c[6] = its mu
//   REPACK_B     x = acc (coefficient form) part 0 += (c[1] mod p_l) centered(b_row) at the row's position
//                (y = PBS outputs, z = int32 positions [count]); c[2] = p1 mod q
#define PC_TFHE_PBS_MS 0
#define PC_TFHE_PBS_INIT 1
#define PC_TFHE_PBS_STEP 2
#define PC_TFHE_PBS_EXTRACT 3
#define PC_TFHE_KS_DIGITS 4
#define PC_TFHE_KS_RECOMBINE 5
#define PC_TFHE_RESCALE_P1 6
#define PC_TFHE_RS_DIGITS 7
#define PC_TFHE_MAC 8
#define PC_TFHE_RS_EXTRACT 9
#define PC_TFHE_REPACK_DIGITS 10
#define PC_TFHE_REPACK_MAC 11
#define PC_TFHE_REPACK_SCATTER 12
#define PC_TFHE_PBS_ROTATE 13
#define PC_TFHE_REPACK_RING 14
#define PC_TFHE_REPACK_RMAC 15
#define PC_TFHE_REPACK_C0 16
#define PC_TFHE_REPACK_FIN 17
#define PC_TFHE_PBS_KEYBUNDLE 18
#define PC_TFHE_REPACK_COMB 19
#define PC_TFHE_LWE_LIN 20
#define PC_TFHE_PACK_DIGITS 21
#define PC_TFHE_PACK_MAC 22
#define PC_TFHE_PACK_FIN 23
#define PC_TFHE_PACK_RBASIS 24
#define PC_TFHE_PACK_RDIG 25
#define PC_TFHE_PACK_RMAC 26
#define PC_TFHE_PACK_RFIN 27
#define PC_TFHE_KS_REGEN 28
struct TfheArgs {
    int32_t op, n, count, i0, i1, i2, i3, i4;
    void* x;
    const void* y;
    const void* z;
    const void* w;
    const void* tw;
    const void* tws;
    uint64_t q, m;
    uint64_t c[8];
};
static_assert(sizeof(TfheArgs) == 32 + 6 * 8 + 16 + 64, "TfheArgs layout");

// ------------------------------------------------------------------------------------------------ KernelTable
// One table per (W, MM) instantiation, exported as `extern "C" const KernelTable* pc_table_<w>_<mm>()`.
// Every launcher: (args, stream) -> cudaError_t of the launch (0 = ok; -1/-2 = argument out of the kernel's range).
struct KernelTable {
    uint32_t abi;         // PC_KERNELS_ABI
    uint32_t word_bytes;  // sizeof(W)
    uint32_t mm;          // 0 Barrett64, 1 Barrett32, 2 Montgomery
    uint32_t log_n;       // PC_LOGN
    int (*ntt_fwd)(const NttArgs*, cudaStream_t);
    int (*ntt_inv)(const NttArgs*, cudaStream_t);
    int (*bconv)(const BconvArgs*, cudaStream_t);
    int (*ew_add)(const EwArgs*, cudaStream_t);
    int (*ew_scale)(const EwArgs*, cudaStream_t);
    int (*ew_sub_mul)(const EwArgs*, cudaStream_t);
    int (*ew_copy)(const EwArgs*, cudaStream_t);
    int (*pt_dot)(const PtDotArgs*, cudaStream_t);
    int (*ks_dot)(const KsArgs*, cudaStream_t);
    int (*ks_dot_regen)(const KsRegenArgs*, cudaStream_t);
    int (*ksk_expand)(const KskExpandArgs*, cudaStream_t);
    int (*cts_fused)(const CtsArgs*, cudaStream_t);
    int (*tensor)(const TensorArgs*, cudaStream_t);
    int (*md_epilogue)(const MdEpiArgs*, cudaStream_t);
    int (*wsum)(const WsumArgs*, cudaStream_t);
    int (*add_const)(const AddConstArgs*, cudaStream_t);
    int (*mul_table)(const MulTableArgs*, cudaStream_t);
    int (*rescale_coef)(const RescaleArgs*, cudaStream_t);
    int (*rescale_combine)(const RescaleCombineArgs*, cudaStream_t);
    int (*automorph)(const AutomorphArgs*, cudaStream_t);
    int (*encode)(const EncodeArgs*, cudaStream_t);
    int (*encrypt)(const EncryptArgs*, cudaStream_t);
    int (*ksk_gen)(const KskGenArgs*, cudaStream_t);
    int (*ksk_unpack)(const KskUnpackArgs*, cudaStream_t);
    int (*mod_raise)(const ModRaiseArgs*, cudaStream_t);
    int (*small_int)(const SmallIntArgs*, cudaStream_t);
    int (*spru_extract)(const SpruExtractArgs*, cudaStream_t);
    int (*spru_fft_pass)(const SpruFftArgs*, cudaStream_t);
    int (*spru_scatter)(const SpruScatterArgs*, cudaStream_t);
    int (*cts_fused_regen)(const CtsRegenArgs*, cudaStream_t);
    int (*ks_dot_key)(const KsKeyArgs*, cudaStream_t);
    int (*pcmm)(const PcmmArgs*, cudaStream_t);
    int (*ccmm)(const CcmmArgs*, cudaStream_t);
    int (*wsum_k)(const WsumKArgs*, cudaStream_t);
    int (*rescale_combine_to)(const RescaleCombineToArgs*, cudaStream_t);
    int (*md_epilogue_to)(const MdEpiToArgs*, cudaStream_t);
    int (*small_int1)(const SmallInt1Args*, cudaStream_t);
    int (*coeff_sum)(const CoeffArgs*, cudaStream_t);
    int (*mul_add)(const MulAddArgs*, cudaStream_t);
    int (*rescale_fwd)(const RescaleNttArgs*, cudaStream_t);
    int (*mul_add_n)(const MulAddNArgs*, cudaStream_t);
    int (*tensor_y)(const TensorYArgs*, cudaStream_t);
    int (*wsum_multi)(const WsumMultiArgs*, cudaStream_t);
    // ABI 20: bconv for jobs of more than 16 sources (u32 words: up to 48), the same formula
    int (*bconv_wide)(const BconvArgs*, cudaStream_t);
    int (*tfhe)(const TfheArgs*, cudaStream_t);
    // ABI 23: tensor over up to PC_TSUM_MAX pairs
    int (*tensor_sum)(const TensorSumArgs*, cudaStream_t);
    int (*tensor_multi)(const TensorMultiArgs*, cudaStream_t);
    int (*tensor_seeded)(const TensorSeededArgs*, cudaStream_t);
    int (*ew_many)(const EwManyArgs*, cudaStream_t);
    int (*submul_many)(const SubMulManyArgs*, cudaStream_t);
    int (*pack_split)(const PackSplitArgs*, cudaStream_t);
    int (*pack_dot)(const PackDotArgs*, cudaStream_t);
    int (*coeff_many)(const CoeffManyArgs*, cudaStream_t);
    // ABI 32
    int (*ks_dot_pairs)(const KsPairsArgs*, cudaStream_t);
    // ABI 33
    int (*conv_ntt)(const ConvNttArgs*, cudaStream_t);
    // ABI 34
    int (*ks_steps)(const KsStepsArgs*, cudaStream_t);
};
static_assert(sizeof(KernelTable) == 16 + 56 * 8, "KernelTable layout");

// ------------------------------------------------------------------------------------------------ ring tables
// One table per (W, MM, log_n), exported as `extern "C" const RingTable* pc_ring_<w>_<log_n>()`: the transforms
// and row kernels that take the ring size from the instantiation (NttArgs rows at roff[i] * 2^log_n, twiddle tables
// [prime id][2^log_n]; EwArgs/BconvArgs rows of 2^log_n words).
//   ntt_fwd / ntt_inv: the fastest transform of the size; ntt_fwd_g / ntt_inv_g: always the generic shared-memory one.
struct RingTable {
    uint32_t abi;  // PC_RING_ABI
    uint32_t word_bytes;
    uint32_t mm;
    uint32_t log_n;
    int (*ntt_fwd)(const NttArgs*, cudaStream_t);
    int (*ntt_inv)(const NttArgs*, cudaStream_t);
    int (*ntt_fwd_g)(const NttArgs*, cudaStream_t);
    int (*ntt_inv_g)(const NttArgs*, cudaStream_t);
    int (*bconv)(const BconvArgs*, cudaStream_t);
    int (*ew_add)(const EwArgs*, cudaStream_t);
    int (*ew_scale)(const EwArgs*, cudaStream_t);
    int (*ew_sub_mul)(const EwArgs*, cudaStream_t);
    int (*ew_copy)(const EwArgs*, cudaStream_t);
};
static_assert(sizeof(RingTable) == 16 + 9 * 8, "RingTable layout");
