// Launch choices that depend on the card: which of several kernels with the same words runs, at what granularity. The
// defaults are the ones timed on sm_120 (RTX PRO 6000) and serve every card without its own entry in `tune_of`; a PC_TUNE_*
// variable wins over both (sweeps on a rented card: no rebuild). Read once per process; `tune()` is writable (kbench).
#pragma once
#include <cstdio>
#include <cstdlib>
#include "arith.cuh"

namespace pc {
struct Tune {
    int cols8_max = 9;    // NTT chunks of at most this many rows run the 8-column 3 + 3 + 2 stage column pass
    int cols8_inv = -1;   // the same bound for inverse transforms alone (-1: cols8_max). B200, 26 rows: 14.6 -> 12.6 us; forward ones lose from 18 rows on
    int cols_w = 16;      // columns per block of the 4 + 4 stage column pass: 16 (256 threads), 8 (128) or 4 (64: 16-byte runs, four times
                          // the blocks of 16, so that 8-48 rows spread evenly over the SMs; 4 moves the float inverse column pass too, 8 does not)
    int cols32 = 0;       // column passes of at least this many rows on 32-column blocks (512 threads; whole 128-byte lines, integer butterflies); 0 = off
    int cols32_at = 7;    // ... where: 1 forward, 2 inverse, 4 rescales
    int ntt_chunk = 0;    // rows of a transform's launch pair, whatever the caller asks (128); 0 = the caller's
    int rows_occ = 10;    // NTT row passes: blocks per SM of the launch bound (10: up to 48 registers; 12: 40; 14: 32, sm_100 only: sm_120 holds 12)
    int rows16 = 0;       // NTT row passes as 16 x 16 (ntt_fwd_rows_q): 2, 3, 4 = that many of the last four stages read their full twiddles; 0 = off
    int rows_bulk = 0;    // NTT row passes with bulk copies (ntt_bulk.cuh): 1 = twiddles and forward words, 2 = and whole lines, 3 = 2 with the last stage's twiddles in two factors; 0 = off
    int rows_bulk_at = 3; // ... of 1 = the forward, 2 = the inverse pass
    int rows_bulk_min = 0, rows_bulk_max = 0;  // ... for chunks of this many rows (max 0: no limit)
    int rows16_min = 0;   // ... for chunks of at least this many rows
    // The row pass of each direction and size, over the four switches above (PC_TUNE_ROWS_TAB, e.g. "f16=d,f999=b2,i36=b3,i999=q4":
    // forward chunks of at most 16 rows on the diet pass, the others ROWS_BULK=2; inverse ones of at most 36 rows ROWS_BULK=3,
    // the others ROWS16=4). Kernels: d (diet, PC_TUNE_ROWS_OCC applies), b1 b2 b3 (bulk), q2 q3 q4 (16 x 16), v w x (diet with
    // 256-bit accesses, whole sectors: v the output step's x asked into L1 first, w into registers, the inverse the same for both;
    // x as v with two rows a warp, the second's words asked into L1 before the first's work; t u s (ntt_rows_t.cuh, both directions:
    // 16 x 16 with two transposes, 4-byte accesses, one twiddle table: t forward quotients in doubles where FP64 is full-rate, u
    // and elsewhere t the Shoup companions computed, the inverse computes them for both; s both tables read, either direction).
    // Entries o<rows>=k choose for the forward passes with an output step alone (none: they take the f entries).
    // A size past the last entry, or a direction without one, takes the switches above. The float passes (PC_TUNE_NTT_FP) win over
    // it. Off: empty.
    int rows_tab_n[3] = {0, 0, 0};         // entries: forward (f), inverse (i), forward with an output step (o; none: f)
    int rows_tab_max[3][8] = {}, rows_tab_k[3][8] = {};  // ... most rows, kernel (1 d, 2..4 b1..b3, 5..7 q2..q4, 8 v, 9 w, 10 x, 11 t, 12 u, 13 s), by rising most rows
    int rows_pf = 0;      // diet row passes of chunks of at most this many rows prefetch their twiddles' lines into L1 before the
                          // dependent wait (forward) or at once (inverse), so that the wait and the data's round trip hide them; 0 = off
    int ntt1 = 0;         // transforms of at most this many rows run in one launch, a cluster of blocks a row (ntt_cluster.cuh); 0 = off
    int ntt1_cs = 0;      // ... blocks per cluster: 16 (0: 16, or 8 where 16 cannot run) or 8
    int ntt1_tw = 0;      // ... last stages with stored twiddles: 3 or 4 (0: 4 up to 16 rows, else 3)
    int ntt_fp = 0;       // transform passes with quotients in doubles (ntt_fp.cuh, for sm_100; primes below 2^28): 2, 3, 4 = the first so many of each four stages, the others in integers; 0 = off
    int ntt_fp_at = 31;   // ... where: 1 forward columns, 2 forward rows, 4 inverse rows, 8 inverse columns, 16 weight sums (coeff_fp.cuh; at most 3 stages)
    int ntt_fp_min = 0;   // ... for chunks of at least this many rows
    int ntt_fp_max = 0;   // ... for chunks of at most this many rows (0: any) ...
    int ntt_fp_fmax = 0;  // ... and of this many in forward transforms (0: ntt_fp_max). B200: they gain up to 64 rows, lose at 128
    int ntt_fp_occ = 0;   // ... weight sums: 1 = four blocks per SM, not three (128 registers for 168, 7 % more instructions)
    int fp_red = 0;       // key dots, fused stages and tensors reduce their sums in doubles (fpred.cuh; sm_100 only)
    int cntt = 0;         // key-switch conversions with their transforms in one launch (ntt_conv.cuh): the most target rows of a launch that takes it; 0 = off
    int cntt_ns = 4;      // ... the most sources whose inverse transforms run inside it (up to 9 otherwise: the ordinary inverse before it)
    int cntt_g = 0;       // ... target rows per cluster (0: by `convntt::plan`)
    int rs1 = 0;          // the same for rescales; 0 = off
    int ccols = 0;        // conversions with the forward column pass of their targets in one launch (conv_cols.cuh): the most target rows of a launch that takes it; 0 = off; before slab
    int slab = 0;         // small conversions: the inverse column pass, the conversion and the forward column pass in one launch (ntt_slab.cuh): the most target rows of a launch that takes it; 0 = off; before cntt
    int slab_rs = 0;      // ... the same for rescales
    int slab_c = 0;       // ... columns per block: 2, 4 or 8 (0: the most that give about a block per SM)
    int slab_g = 0;       // ... groups a job's targets are split into, each with its own inverse of the sources (0: 1)
    int ks_mid = 0;       // > 0: the digits' last forward pass, the key dot and the ModDown's first inverse pass of a small key switch in one launch (ks_mid.cuh), the column passes and conversions around it in launches of their own; pc-gpu reads the value as the most Q rows
    // (PC_TUNE_KS_COL, read by pc-gpu: 1, 2 = the column passes and conversion on either side of that launch in one of their own, ks_cols.cuh)
    int ks_kpf = 0;       // ... the stored key's rows of that launch into L2 ahead of their loads: 1 = by its blocks as they start, 2 = by the column launch before it (PC_TUNE_KS_COL), 3 = both; sm_90 on
    int ks_mid_bulk = 0;  // ... 1 = that launch reads by bulk copies, digits, key and c0 all asked for at once; sm_90 on
    int ks_mid_occ = 8;   // blocks per SM that launch leaves registers for: 8 or 6 (no spill)
    int ks_mid_t = 0;     // that launch as 16 x 16 rows with 4-byte accesses alone (ks_mid_t.cuh), before ks_mid_bulk: 1 = twiddles past stage 12 from one table, 2 = in factors, 3 = as 1 with both key halves asked for at once
    int ks_mid_t_min = 27;  // ... for launches of at least so many rows, Q and special (27: 14 Q rows, the least of two digits); ks_mid below. RTX PRO 6000: ahead from 15 Q rows on, behind at 13 and fewer
    int lin_t = 0;        // the forward row pass with epilogue 5 the same way (ntt_lin_t.cuh): 1, 2 as ks_mid_t
    int ks_steps = 0;     // 1 = a small key switch in five launches (ks_mid.cuh, ks_steps); its dot is the middle launch: PC_TUNE_DOT, DOT_RUN, DEP & 1 then act on a split Q dot only
    int bconv_wave = 12;  // base conversion: a job's targets are split until a launch has this many blocks per SM ...
    int bconv_min = 8;    // ... or this few targets per block
    int bconv_big = 10;   // blocks per SM past which the 12-blocks-per-SM kernel runs
    int bconv_fp = 0;     // base conversion of u32 words: 1 = compile-time source counts; 2 = also quotients in doubles (sm_100: FP64 at half the FP32 rate; 1/64 on sm_120)
    int bconv_tc = 0;     // base conversion of u32 words on the int8 tensor cores (bconv_tc.cuh): a job's targets are split until a launch has this many 256-thread blocks per SM (1 to 4); 0 = off; wins over bconv_fp
    int bconv_tc_min = 0; // ... for launches whose longest job has at least this many targets
    int bconv_tc05 = 0;   // ... n > 0 = on sm_100's tcgen05 instructions (bconv_tc05.cuh), at most n targets per block (16, 32, 64); 0 = off; wins over bconv_tc
    int bconv_tc05_min = 1;  // ... for launches of at least this many jobs
    int bconv_loop = 0;   // ... 1 = in one wave, each block going through several coefficient chunks (bconv_tcl.cuh)
    int bconv_line = 0;   // ... launches of at most this many rows (jobs x target parts) move whole 128-byte lines (bconv_line.cuh); 0 = off
    int bconv_tab = 0;    // ... launches of at most this many rows copy their constants from a table made with the plan (bconv_table.cuh; read by the driver too, pc-gpu bconv); 0 = off
    int bconv_quick = 0;  // ... launches of at most this many rows ask for all their loads at once, jobs in the kernel's arguments (bconv_quick.cuh; read by the driver too: the plans' tables); 0 = off; wins over the two above
    int bconv_quick_fill = 0;  // ... there: 1 = as many blocks a job and part as the card has SMs, the lines dealt evenly to their warps
    int bconv_quick_fp = 0;  // ... there, on sm_100: 1 = the exact jobs' u, 2 = the last reduction's quotient in doubles, 3 = both
    int coeff_lz = 0;     // weight sums: 1 = lazy butterflies, 16-column / 4-warp blocks, dependent launch; 2 = also two warps per row
    int coeff_int = 0;    // several weight sums a launch (coeffmany.cuh): 1 = the coefficients rounded in integers, no FP64
    int coeff_bulk = 0;   // ... the column pass takes up to this many limbs of a row per block, one rounding for all of them (coeffbulk.cuh); 0 = off
    int coeff_bulk_rows = 0;  // ... the row pass as 16 x 16 with lazy sums: 1 = 4 blocks per SM, 2 = 3 (more registers); 0 = off
    int coeff_dot = 0;    // ... the sums of stored rows: 1 = no reduction before the last term (primes below 2^28); 0 = every 8 terms
    int pcmm = 0;         // 1 = the plaintext-matrix product's faster kernels (pcmmfast.cuh)
    int pcmm_ks = 0;      // with pcmm: its pack-back key switch without a digit buffer, this many pieces a block (read by the driver, pc-gpu matmul)
    int ccmm = 0;         // 1 = the ciphertext-matrix product's (ccmmfast.cuh)
    int dense = 1;        // stored keys at K = 1: digits in flight in the 16-byte-load kernels (1, 2, 3, 6; 0 = plain kernels)
    int dense_occ = 0;    // the same kernels: 1 = bounded to 6 blocks per SM (up to 80 registers; 0 = no bound)
    int dot = 0;          // key-switch dots (stored, regenerated, summed; ksbulk.cuh): 10 + d = their reads by bulk copies, d rotations in flight; 0 = off
    int dot_kb = 64;      // ... at most this many KB of shared memory a block (else fewer rotations in flight, else the other kernels)
    int dot_min = 0;      // ... for at least this many rows
    int dot_run = 0;      // one ciphertext, one rotation, stored keys (ksrun.cuh): blocks of several 512-slot runs, all resident at once: 1 = on, 2 = also a dependent launch; 0 = off; wins over `dot`
    int dot_run_max = 0;  // ... for at most this many rows (0: any)
    int dense_k = 1;      // largest K of the 16-byte-load key-switch dot (1, 2, 4)
    int stage_g1 = 0;     // stored keys: 1 = a stage of one giant step runs a kernel without the second step's sums
    int stage = 0;        // stored keys, CtS / StC stages (ctsbulk.cuh): 1, 2 = lazy sums, that many digits in flight; 10 + d = also bulk copies to shared memory, d baby steps in flight
    int stage_k = 0;      // ... stages of several ciphertexts (ctsbulk_k.cuh): 10 k + d = at most k of them (1, 2, 4) per block, d baby steps in flight; 0 = off
    int rq_k = 0;         // regenerated keys, stages of several ciphertexts (cts_fused_rqk): at most this many (2, 4) per thread group, up to 4 giant steps a launch; 0 = off
    int rq_g = 3;         // ... for launches of at least this many giant steps: 3 = the StC stages (four), where it gains, and not CtS (two), where it does not; 1 = all
    int rq_occ = 0;       // ... 1 = its variants with one more block per SM (fewer registers, more instructions)
    int carveout = 0;     // percent of the shared memory every launch asks for (inst/launch.cu); 0 = the driver's choice per kernel
    int carve_dep = 0;    // the same for dependent launches only (transform passes, conversions), the others keep their own; carveout wins
    int pdl = 1;          // dependent launches: 1 = all, 0 = none (faster on sm_100 for chains of up to about 64 rows, slower on sm_120), n > 1 = only grids of n rows or more
    int pdl_more = 0;     // more overlap of a chain's launches: 1 = inverse row passes are dependent launches, 2 = forward row passes let the next launch start, 3 = both; 0 = off
    int ntt_pair = 0;     // row passes over two halves with the same primes (c0 and c1) take both in one thread (ntt_pair.cuh): 1 = both directions, 2 = forward, 3 = inverse; 0 = off
    int spread = 0;       // dependent launches of fewer blocks than the card holds, spread over its SMs (`spread_bytes`, inst/launch.cu): 1 = blocks of 256 threads or more (the column passes), 2 = all; 0 = off
    int spread_kb = 0;    // ... at this shared memory split in KB (0: the card's largest; 132: the one most kernels run at on sm_100)
    int dep = 0;          // more launches made dependent (placed while the kernel before them drains), a sum of: 1 = key-switch dots, 2 = first passes of inverse transforms, 4 = element-wise kernels, tensors, weighted sums; 0 = off
    int key_pack = 0;     // kbench only (no variable): the cts kernel reads `a` and `b` packed as KeyTab says
};
// PC_TUNE_ROWS_TAB into t (see Tune::rows_tab_n); false: not understood (the table is left empty)
inline bool parse_rows_tab(Tune& t, const char* e) {
    t.rows_tab_n[0] = t.rows_tab_n[1] = t.rows_tab_n[2] = 0;
    if (!e) return true;
    for (const char* c = e; *c;) {
        if (*c == ',' || *c == ' ') { ++c; continue; }
        const int d = *c == 'f' ? 0 : *c == 'i' ? 1 : *c == 'o' ? 2 : -1;
        char* end = nullptr;
        const long mx = d < 0 ? 0 : strtol(c + 1, &end, 10);
        if (d < 0 || !end || *end != '=' || mx <= 0 || t.rows_tab_n[d] == 8) return t.rows_tab_n[0] = t.rows_tab_n[1] = t.rows_tab_n[2] = 0, false;
        const char k = end[1], v = end[1] ? end[2] : 0;
        const int code = k == 'd' ? 1 : k == 'b' && v >= '1' && v <= '3' ? 1 + (v - '0') : k == 'q' && v >= '2' && v <= '4' ? 3 + (v - '0') : k == 'v' ? 8 : k == 'w' ? 9 : k == 'x' ? 10 : k == 't' ? 11 : k == 'u' ? 12 : k == 's' ? 13 : 0;
        if (!code) return t.rows_tab_n[0] = t.rows_tab_n[1] = t.rows_tab_n[2] = 0, false;
        int i = t.rows_tab_n[d]++;
        for (; i > 0 && t.rows_tab_max[d][i - 1] > mx; --i) t.rows_tab_max[d][i] = t.rows_tab_max[d][i - 1], t.rows_tab_k[d][i] = t.rows_tab_k[d][i - 1];
        t.rows_tab_max[d][i] = (int)mx, t.rows_tab_k[d][i] = code;
        c = end + (k == 'd' || k == 'v' || k == 'w' || k == 'x' || k == 't' || k == 'u' || k == 's' ? 2 : 3);
    }
    return true;
}
// the row-pass kernel PC_TUNE_ROWS_TAB gives a chunk of m rows (0: none, the other switches decide)
// (kind 0 forward, 1 inverse, 2 forward with an output step: its own entries (o) where there are any, else the forward's)
inline int rows_tab_pick(const Tune& t, int kind, int m) {
    if (kind == 2 && !t.rows_tab_n[2]) kind = 0;
    for (int i = 0; i < t.rows_tab_n[kind]; ++i)
        if (m <= t.rows_tab_max[kind][i]) return t.rows_tab_k[kind][i];
    return 0;
}
// compute capability of the current device as major * 10 + minor (100: B200, 120: RTX PRO 6000); 0 when it cannot be read
inline int card_arch() {
    int d = 0, a = 0, b = 0;
    if (cudaGetDevice(&d) != cudaSuccess || cudaDeviceGetAttribute(&a, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess ||
        cudaDeviceGetAttribute(&b, cudaDevAttrComputeCapabilityMinor, d) != cudaSuccess)
        return 0;
    return a * 10 + b;
}
// the FP64 paths (ntt_fp, bconv_fp = 2) run on sm_100 only: 64 FP64 lanes per SM there, 2 on sm_120 (bconv_fp = 2 measured
// 5.6 times slower), whatever the variables say
inline bool fp64_full() {
#ifdef PC_FP_ANYWHERE  // kbench only: KBENCH_FP_ANY=1 runs these paths, slowly, on another card to check their words
    static const bool f = card_arch() == 100 || getenv("KBENCH_FP_ANY");
#else
    static const bool f = card_arch() == 100;
#endif
    return f;
}
// Shared memory a block must hold (bytes, its static part included) for a launch to lie flat on the card. A dependent launch
// is placed while the kernel before it drains: the SMs that empty first take blocks up to their limit, so a launch of one or
// two blocks per SM runs as deep as a full one on a few SMs and the others idle. B200, inverse column passes (32 registers,
// 18 KB: 8 blocks per SM): the same 8.6 us from 176 to 860 blocks. With every block this large only `depth` = ceil(blocks /
// SMs) of them fit an SM. 0: the launch fills the card at its own limit, or its blocks are that large already.
struct SmLimits {
    int sms, blocks, warps, regs, split_kb;  // the card's SMs; blocks, warps and 32-bit registers per SM; the split's shared memory
};
inline int spread_bytes(const SmLimits& c, long blocks, int threads, int regs, int shared) {
    if (c.sms <= 0 || blocks <= 0 || threads <= 0) return 0;
    const int w = (threads + 31) / 32, r = (max(regs, 1) + 7) / 8 * 8, split = c.split_kb * 1024;
    const int cap = min(min(c.blocks, c.warps / w), min(c.regs / (32 * w * r), split / (shared + 1024)));  // 1 KB a block is reserved
    const long depth = (blocks + c.sms - 1) / c.sms;
    if (depth >= cap) return 0;
    const int need = (split / ((int)depth + 1) / 1024 + 1) * 1024;
    return need > shared && (need + 1024) * depth <= split ? need : 0;
}
// While one of these is alive with `on`, this thread's plain launches are dependent ones (inst/launch.cu). Only around kernels
// that wait before they read (DepScope, or their own pdl_wait).
inline thread_local bool dep_launch = false;
struct DepLaunch {
    const bool was = dep_launch;
    explicit DepLaunch(bool on) { dep_launch = on; }
    ~DepLaunch() { dep_launch = was; }
};
inline Tune tune_of(int arch) {
    Tune t;
    (void)arch;  // no card has its own entry yet: kbench's sweep on that card decides
    return t;
}
inline Tune& tune() {
    static Tune t = [] {
        Tune v = tune_of(card_arch());
        auto rd = [](const char* k, int& x) {
            if (const char* e = getenv(k)) x = atoi(e);
        };
        rd("PC_TUNE_DEP", v.dep);
        rd("PC_TUNE_COLS8_MAX", v.cols8_max);
        rd("PC_TUNE_COLS8_INV", v.cols8_inv);
        rd("PC_TUNE_COLS_W", v.cols_w);
        rd("PC_TUNE_COLS32", v.cols32);
        rd("PC_TUNE_COLS32_AT", v.cols32_at);
        rd("PC_TUNE_NTT_CHUNK", v.ntt_chunk);
        rd("PC_TUNE_ROWS_OCC", v.rows_occ);
        rd("PC_TUNE_ROWS16", v.rows16);
        rd("PC_TUNE_ROWS16_MIN", v.rows16_min);
        rd("PC_TUNE_ROWS_BULK", v.rows_bulk);
        rd("PC_TUNE_ROWS_BULK_AT", v.rows_bulk_at);
        rd("PC_TUNE_ROWS_BULK_MIN", v.rows_bulk_min);
        rd("PC_TUNE_ROWS_BULK_MAX", v.rows_bulk_max);
        rd("PC_TUNE_ROWS_PF", v.rows_pf);
        if (const char* e = getenv("PC_TUNE_ROWS_TAB"))
            if (!parse_rows_tab(v, e)) fprintf(stderr, "PC_TUNE_ROWS_TAB=%s not understood: ignored\n", e);
        rd("PC_TUNE_NTT1", v.ntt1);
        rd("PC_TUNE_NTT1_CS", v.ntt1_cs);
        rd("PC_TUNE_NTT1_TW", v.ntt1_tw);
        rd("PC_TUNE_NTT_FP", v.ntt_fp);
        rd("PC_TUNE_NTT_FP_AT", v.ntt_fp_at);
        rd("PC_TUNE_NTT_FP_MIN", v.ntt_fp_min);
        rd("PC_TUNE_NTT_FP_MAX", v.ntt_fp_max);
        rd("PC_TUNE_NTT_FP_FMAX", v.ntt_fp_fmax);
        rd("PC_TUNE_NTT_FP_OCC", v.ntt_fp_occ);
        rd("PC_TUNE_FP_RED", v.fp_red);
        rd("PC_TUNE_CNTT", v.cntt);
        rd("PC_TUNE_CNTT_NS", v.cntt_ns);
        rd("PC_TUNE_CNTT_G", v.cntt_g);
        rd("PC_TUNE_RS1", v.rs1);
        rd("PC_TUNE_CCOLS", v.ccols);
        rd("PC_TUNE_SLAB", v.slab);
        rd("PC_TUNE_SLAB_RS", v.slab_rs);
        rd("PC_TUNE_SLAB_C", v.slab_c);
        rd("PC_TUNE_SLAB_G", v.slab_g);
        rd("PC_TUNE_KS_STEPS", v.ks_steps);
        rd("PC_TUNE_KS_MID", v.ks_mid);
        rd("PC_TUNE_KS_MID_OCC", v.ks_mid_occ);
        rd("PC_TUNE_KS_MID_T", v.ks_mid_t);
        rd("PC_TUNE_KS_MID_T_MIN", v.ks_mid_t_min);
        rd("PC_TUNE_LIN_T", v.lin_t);
        rd("PC_TUNE_KS_KPF", v.ks_kpf);
        rd("PC_TUNE_KS_MID_BULK", v.ks_mid_bulk);
        rd("PC_TUNE_BCONV_WAVE", v.bconv_wave);
        rd("PC_TUNE_BCONV_MIN", v.bconv_min);
        rd("PC_TUNE_BCONV_BIG", v.bconv_big);
        rd("PC_TUNE_BCONV_FP", v.bconv_fp);
        rd("PC_TUNE_BCONV_TC", v.bconv_tc);
        rd("PC_TUNE_BCONV_TC_MIN", v.bconv_tc_min);
        rd("PC_TUNE_BCONV_LOOP", v.bconv_loop);
        rd("PC_TUNE_BCONV_LINE", v.bconv_line);
        rd("PC_TUNE_BCONV_TAB", v.bconv_tab);
        rd("PC_TUNE_BCONV_QUICK", v.bconv_quick);
        rd("PC_TUNE_BCONV_QUICK_FP", v.bconv_quick_fp);
        rd("PC_TUNE_BCONV_QUICK_FILL", v.bconv_quick_fill);
        rd("PC_TUNE_BCONV_TC05", v.bconv_tc05);
        rd("PC_TUNE_BCONV_TC05_MIN", v.bconv_tc05_min);
        rd("PC_TUNE_COEFF_LZ", v.coeff_lz);
        rd("PC_TUNE_COEFF_INT", v.coeff_int);
        rd("PC_TUNE_COEFF_BULK", v.coeff_bulk);
        rd("PC_TUNE_PCMM", v.pcmm);
        rd("PC_TUNE_PCMM_KS", v.pcmm_ks);
        rd("PC_TUNE_CCMM", v.ccmm);
        rd("PC_TUNE_COEFF_BULK_ROWS", v.coeff_bulk_rows);
        rd("PC_TUNE_COEFF_DOT", v.coeff_dot);
        rd("PC_DENSE_DIGITS", v.dense);
        rd("PC_TUNE_DENSE_OCC", v.dense_occ);
        rd("PC_TUNE_DOT", v.dot);
        rd("PC_TUNE_DOT_KB", v.dot_kb);
        rd("PC_TUNE_DOT_MIN", v.dot_min);
        rd("PC_TUNE_DOT_RUN", v.dot_run);
        rd("PC_TUNE_DOT_RUN_MAX", v.dot_run_max);
        rd("PC_TUNE_DENSE_K", v.dense_k);
        rd("PC_TUNE_STAGE_G1", v.stage_g1);
        rd("PC_TUNE_STAGE", v.stage);
        rd("PC_TUNE_STAGE_K", v.stage_k);
        rd("PC_TUNE_RQ_K", v.rq_k);
        rd("PC_TUNE_RQ_G", v.rq_g);
        rd("PC_TUNE_RQ_OCC", v.rq_occ);
        rd("PC_TUNE_CARVEOUT", v.carveout);
        rd("PC_TUNE_CARVE_DEP", v.carve_dep);
        rd("PC_TUNE_PDL", v.pdl);
        rd("PC_TUNE_PDL_MORE", v.pdl_more);
        rd("PC_TUNE_NTT_PAIR", v.ntt_pair);
        rd("PC_TUNE_SPREAD", v.spread);
        rd("PC_TUNE_SPREAD_KB", v.spread_kb);
        if (v.bconv_min < 4) v.bconv_min = 4;
        if (!fp64_full()) v.ntt_fp = 0, v.fp_red = 0, v.bconv_fp = min(v.bconv_fp, 1);
        return v;
    }();
    return t;
}
// PC_TUNE_COLS32: does the column pass of m rows (at = 1 forward, 2 inverse, 4 rescale) take 32-column blocks
inline bool cols32(int m, int at) { return tune().cols32 > 0 && m >= tune().cols32 && (tune().cols32_at & at); }
// rows a launch pair of an n-row transform takes when the caller asks for `chunk` (0: all)
inline int ntt_chunk(int chunk, int n) { return tune().ntt_chunk > 0 ? tune().ntt_chunk : chunk > 0 ? chunk : n; }
}  // namespace pc
