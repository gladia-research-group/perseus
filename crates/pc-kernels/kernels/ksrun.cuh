// ks_dot of one ciphertext and one rotation with stored keys (u32 words) in one flat wave of blocks (PC_TUNE_DOT_RUN; 0 = off).
// Same words as ks_dot_w.
//
// Why: a dot of 6 to 40 rows is short of bytes in flight, not of arithmetic. ks_dot_w takes 512 slots a block, so 13 rows are
// 1,664 blocks, about four waves on the B200, and each block waits for its row's constants, then for its pointers, then for its
// data, one after the other: 9.4 us against 2.4 us of memory time. ks_dot_b asks for the data by bulk copies but keeps the
// blocks. Here a block owns `runs` consecutive runs of 512 slots of a row, two of them in flight, and `runs` is the smallest
// count at which every block of the launch is resident at once; its shared memory is padded so that they lie evenly.
//
// An automorphism maps an aligned group of 4 slots onto one, and the two low bits of the image follow from the first slot's.
#pragma once
#include "bulk.cuh"
#include "chacha.cuh"
#include "tune.cuh"

namespace pc {
namespace ksrun {
constexpr int BX = 128;
constexpr int SLOTS = 4 * BX;
constexpr int RUN = 4 * SLOTS;  // bytes
constexpr int HEAD = 16;        // two mbarriers
constexpr int FLY = 2;          // runs in flight a block
constexpr int RUNS_ROW = N / SLOTS;

struct Args {
    KsArgs ks;
    int32_t sh;    // special key rows lie this many rows below their prime id (ks::key_row)
    int32_t runs;  // of a block: a power of two
};
// bytes of one run in flight: c0, then x, b, a of every digit
__host__ __device__ constexpr int slot_bytes(int ndig) { return (1 + 3 * ndig) * RUN; }

// Runs per block and shared memory per block of a launch of `rows` rows: the fewest runs whose blocks all fit the card at
// once, at most 8 a SM; past 32 runs a block the launch takes waves.
struct Plan {
    int runs, smem;
};
inline Plan plan(int rows, int ndig, int sms, int split_kb, int most) {
    const int split = split_kb * 1024;
    for (int runs = 1;; runs *= 2) {
        const int need = HEAD + min(runs, FLY) * slot_bytes(ndig);
        if (need > most) return {0, 0};
        const int blocks = rows * (RUNS_ROW / runs), depth = (blocks + sms - 1) / sms;
        if (depth <= 8 && depth * (need + 1024) <= split) {
            // the least shared memory at which no more than `depth` blocks fit an SM (tune.cuh, spread_bytes)
            const int pad = (split / (depth + 1) / 1024 + 1) * 1024;
            return {runs, pad > need && (pad + 1024) * depth <= split && pad <= most ? pad : need};
        }
        if (runs == 32) return {runs, need};
    }
}

template <class MM>
__global__ void __launch_bounds__(BX, 8) ks_dot_run(Args G) {
    using W = uint32_t;
    using Wd = uint64_t;
    const KsArgs& A = G.ks;
    const DepScope dep(A.c0_mode & KS_RIDE, A.c0_mode & KS_QUIET);
    const uint32_t t = A.rows[blockIdx.y];
    const PrimeConst& q = A.pr[t];
    const W p = (W)q.p;
    const int tid = threadIdx.x, nd = A.ndig;
    const bool isq = (int)t < A.nq;
    const int m = A.c0_mode & 3, dt = isq ? A.digit_of[t] : -1;
    const bool want0 = m == 2 || (m == 1 && isq);
    const W pm = want0 && m == 1 ? ((const W*)A.pmod)[t] : 0, pms = want0 && m == 1 ? ((const W*)A.pmods)[t] : 0;
    const uint32_t k = A.autok[0];
    const W *kb = (const W*)A.kb[0], *ka = (const W*)A.ka[0];
    const size_t row0 = (size_t)t * N, krow = ks::key_row((int)t, A.nq, G.sh);
    const uint32_t B0 = blockIdx.x * G.runs * SLOTS;
    const int fly = min(G.runs, FLY), sb_ = slot_bytes(nd);

    extern __shared__ __align__(16) char run_smem[];
    const uint32_t sb = (uint32_t)__cvta_generic_to_shared(run_smem);
    auto ask = [&](int r) {
        const uint32_t mb = sb + 8 * (r % FLY), I = B0 + r * SLOTS;
        uint32_t dst = sb + HEAD + (r % FLY) * sb_;
        bulk::mb_expect(mb, (3 * nd + (want0 ? 1 : 0)) * RUN);
        if (want0) bulk::bulk_n(dst, (const W*)A.c0 + row0 + I, RUN, mb);
        dst += RUN;
        for (int d = 0; d < nd; ++d, dst += 3 * RUN) {
            bulk::bulk_n(dst, d == dt ? (const W*)A.c1 + row0 + I : (const W*)A.modup + d * A.mu_digit_stride + row0 + I, RUN, mb);
            bulk::bulk_n(dst + RUN, kb + d * A.key_digit_stride + krow + I, RUN, mb);
            bulk::bulk_n(dst + 2 * RUN, ka + d * A.key_digit_stride + krow + I, RUN, mb);
        }
    };
    if (tid == 0) {
        bulk::mb_init(sb);
        bulk::mb_init(sb + 8);
    }
    dep.wait();
    __syncthreads();
    if (tid == 0)
        for (int r = 0; r < fly; ++r) ask(r);

    for (int r = 0; r < G.runs; ++r) {
        const uint32_t I = B0 + r * SLOTS + 4 * tid;
        const W* s = (const W*)(run_smem + HEAD + (r % FLY) * sb_) + 4 * tid;
        // the image of the thread's 4 slots: group o0, and out[g] = in[(from >> 2 g) & 3]
        uint32_t o0 = I, from = 0xE4u;
        if (k != 1) {
            const uint32_t o = automorph_slot(k, I);
            o0 = o & ~3u;
            // slot I + u evaluates at exponent index j0 + brev2(u) N / 4, its image at r0 + brev2(u) k N / 4: in the top two
            // bits, top(g) = top(o) + brev2(u) k mod 4, and k k = 1 mod 8
            auto brev2 = [](uint32_t v) { return ((v & 1) << 1) | ((v >> 1) & 1); };
            const uint32_t top = brev2(o & 3u);
            from = 0;
#pragma unroll
            for (uint32_t g = 0; g < 4; ++g) from |= brev2(((brev2(g) + 4u - top) * k) & 3u) << (2 * g);
        }
        bulk::mb_wait(sb + 8 * (r % FLY), (r / FLY) & 1);
        Wd s0[4], s1[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) s0[u] = s1[u] = 0;
        const W* sd = s + SLOTS;
        for (int d = 0; d < nd; ++d, sd += 3 * SLOTS) {
            const V4<W> x = load4<W>(sd), b = load4<W>(sd + SLOTS), a = load4<W>(sd + 2 * SLOTS);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                s0[u] += (Wd)x.v[u] * b.v[u];
                s1[u] += (Wd)x.v[u] * a.v[u];
            }
        }
        V4<W> z = {};
        if (want0) z = load4<W>(s);
        if (r + FLY < G.runs) {
            __syncthreads();  // the run is read: its place takes run r + 2
            if (tid == 0) ask(r + FLY);
        }
        W y0[4], y1[4], r0[4], r1[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            y0[u] = MM::reduce(s0[u], q);
            y1[u] = MM::reduce(s1[u], q);
            if (want0) y0[u] = add<W>(y0[u], m == 1 ? mul_shoup<W>(z.v[u], pm, pms, p) : z.v[u], p);
        }
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t u = (from >> (2 * g)) & 3u;
            r0[g] = chacha::sel4(u, y0[0], y0[1], y0[2], y0[3]);
            r1[g] = chacha::sel4(u, y1[0], y1[1], y1[2], y1[3]);
        }
        W *g0 = (W*)A.out0 + row0 + o0, *g1 = (W*)A.out1 + row0 + o0;
        if (A.c0_mode & KS_ACC) {
            const V4<W> z0 = load4<W>(g0), z1 = load4<W>(g1);
#pragma unroll
            for (int u = 0; u < 4; ++u) r0[u] = add<W>(r0[u], z0.v[u], p), r1[u] = add<W>(r1[u], z1.v[u], p);
        }
        store4<W>(g0, r0[0], r0[1], r0[2], r0[3]);
        store4<W>(g1, r1[0], r1[1], r1[2], r1[3]);
    }
}

// PC_TUNE_DOT_RUN = 1: launched after the kernel before it, 2: as a dependent launch. False: not taken.
template <class MM>
bool launch(const KsArgs& a, int sh, cudaStream_t s) {
    const Tune& t = tune();
    // beside another stream's kernels (a dot forked onto aux: KS_QUIET) or the conversion (KS_RIDE) this kernel gave wrong words of
    // c0 (RTX PRO 6000, jobs 6911, 6924, 6929: none when nothing but the P rows' dot runs beside it; cause unknown): not taken there
    if (a.c0_mode & (KS_QUIET | KS_RIDE)) return false;
    if (t.dot_run <= 0 || a.K != 1 || a.R != 1 || a.ndig < 1 || (a.c0_mode & KS_SUM) || (t.dot_run_max && a.nrows > t.dot_run_max)) return false;
    static const struct Card {
        int sms = 0, split = 0, most = 0;
        Card() {
            int d = 0, m = 0;
            const int arch = card_arch();
            if (arch < 90 || cudaGetDevice(&d) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, d) != cudaSuccess ||
                cudaDeviceGetAttribute(&m, cudaDevAttrMaxSharedMemoryPerBlockOptin, d) != cudaSuccess)
                return;
            split = arch == 100 ? 228 : 100;
            if (cudaFuncSetAttribute(ks_dot_run<MM>, cudaFuncAttributeMaxDynamicSharedMemorySize, m) == cudaSuccess) most = m;
        }
    } card;
    if (!card.most) return false;
    const Plan pl = plan(a.nrows, a.ndig, card.sms, card.split, card.most);
    if (!pl.runs) return false;
    Args G{a, sh, pl.runs};
    cudaLaunchConfig_t c = {};
    c.gridDim = dim3(RUNS_ROW / pl.runs, a.nrows), c.blockDim = dim3(BX), c.dynamicSmemBytes = pl.smem, c.stream = s;
    cudaLaunchAttribute at[2];
    c.attrs = at;
    // the dot before a riding one keeps its full barrier; a riding one is dependent whatever the mode
    if ((t.dot_run >= 2 && !(a.c0_mode & KS_FENCE)) || (a.c0_mode & KS_RIDE)) {
        at[c.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[c.numAttrs++].val.programmaticStreamSerializationAllowed = 1;
    }
    if (t.carveout <= 0) {  // the plan counts on the card's largest split, the one PC_TUNE_SPREAD's launches ask for
        at[c.numAttrs].id = cudaLaunchAttributePreferredSharedMemoryCarveout;
        at[c.numAttrs++].val.sharedMemCarveout = 100;
    }
    cudaLaunchKernelEx(&c, ks_dot_run<MM>, G);
    return true;
}
}  // namespace ksrun
}  // namespace pc
