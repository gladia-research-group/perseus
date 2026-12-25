// Several streamed-weight sums over the same term ciphertexts in one launch pair (args.cuh CoeffManyArgs): sum k of m is
// out_k (+)= sum_{r < n} ct_r * pt_{k r}, the words of one coeffrows.cuh launch per sum. The giant steps of a BSGS product
// read one set of baby steps: the blocks of one ciphertext segment run side by side, one per sum, so its words come from
// memory once, and the launch fills a card that one sum's 32 L blocks leave half empty.
//   cols_many: coeffrows.cuh's 16-column lazy pass over the n m rows; INT: the rounding in integers (coeffround.cuh), for
//              cards whose FP64 rate bounds the pass (one rounding per coefficient and limb);
//   rows_many: rows_mac_lz's 4-warp blocks, grid ((N / 1024) m, L), block x = sum x % m at segment group x / m.
// Stored rows, for cards with free memory: op 1 writes the expanded rows (canonical NTT words, L N per row), op 2 sums them
// (dot_many: no transform); rows with a mirror symmetry keep half their words (PC_COEFF_HALF). Words that are not u32, or primes of 2^30 and more (lazy 0): one coeffrows launch per sum.
#pragma once
#include "coeffbulk.cuh"
#include "coeffround.cuh"
#include "coeffrows.cuh"

namespace pc {
namespace coeffmany {

template <int L, bool INT>
__global__ void __launch_bounds__(256) cols_many(CoeffManyArgs A, coeffrows::ScaleBits sb) {
    using W = uint32_t;
    __shared__ W s[256 * 16];
    __shared__ uint2 st[256];
    pdl_trigger();
    const int r = blockIdx.y / A.L, l = blockIdx.y - r * A.L;
    const uint32_t c = threadIdx.x & 15, q = threadIdx.x >> 4;
    st[threadIdx.x] = ntt::tw2((const W*)A.fw + (size_t)l * N, (const W*)A.fws + (size_t)l * N, threadIdx.x);
    const float* const src = (const float*)A.rows[r] + blockIdx.x * 16 + c;
    W* const a = (W*)A.scratch + ((size_t)r * A.L + l) * N + blockIdx.x * 16 + c;
    const PrimeConst& pk = A.pr[l];
    const W p = (W)pk.p;
    const W p2 = ntt::kp<W>(p, 2);
    const W p8 = L == 2 ? ntt::kp<W>(p, 8) : (W)0;
    W x[16];
    if constexpr (INT) {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint32_t b = *(const uint32_t*)(src + (q + 16 * j) * 256);
            int clamped;
            const uint64_t m = coeffrows::round_mag(b, sb.m, sb.e, &clamped);
            if (clamped && A.overflow) atomicAdd(A.overflow, 1ull);
            const W v = reduce_dw<W>(m, pk);
            // (a NaN counts as positive)
            x[j] = ((b >> 31) && (b << 1) <= 0xff000000u && v != 0) ? p - v : v;
        }
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) x[j] = coeffrows::residue<W>(src[(q + 16 * j) * 256], A.scale, pk, A.overflow);
    }
    __syncthreads();
#pragma unroll
    for (int sg = 0; sg < 4; ++sg) {  // m = 1..8
        const int h = 8 >> sg, m = 1 << sg;
#pragma unroll
        for (int j = 0; j < 16; ++j)
            if ((j & h) == 0) {
                const uint2 t = st[m + j / (2 * h)];
                ntt::ct_lz<W, L>(x[j], x[j + h], t.x, t.y, p, p2, p8, sg + 1);
            }
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) s[(q + 16 * j) * 16 + c] = x[j];
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 16; ++u) x[u] = s[(16 * q + u) * 16 + c];
#pragma unroll
    for (int sg = 0; sg < 4; ++sg) {  // m = 16..128
        const int h = 8 >> sg, m = 16 << sg;
#pragma unroll
        for (int u = 0; u < 16; ++u)
            if ((u & h) == 0) {
                const uint2 t = st[m + (m >> 4) * q + u / (2 * h)];
                ntt::ct_lz<W, L>(x[u], x[u + h], t.x, t.y, p, p2, p8, sg + 5);
            }
    }
#pragma unroll
    for (int u = 0; u < 16; ++u) *ntt::boff(a, ((16 * q + u) * 256) << 2) = x[u];
}

// the eight accumulators of both parts from output k (accumulate) or zero, `at` words into part 0
template <class W>
__device__ __forceinline__ void acc_load(const CoeffManyArgs& A, int k, size_t at, uint64_t (&a0)[8], uint64_t (&a1)[8]) {
#pragma unroll
    for (int u = 0; u < 8; ++u) a0[u] = a1[u] = 0;
    if (!A.accumulate) return;
    const W* o = (const W*)A.outs[k] + at;
    const V4<W> x0 = load4<W>(o), x1 = load4<W>(o + 4), y0 = load4<W>(o + A.part_stride), y1 = load4<W>(o + A.part_stride + 4);
#pragma unroll
    for (int u = 0; u < 4; ++u) a0[u] = x0.v[u], a0[4 + u] = x1.v[u], a1[u] = y0.v[u], a1[4 + u] = y1.v[u];
}

// STORE: the expanded rows themselves onto outs[row] (L N words each), grid (N / 1024, n m L), instead of the sums
template <class MM, int L, bool STORE>
__global__ void __launch_bounds__(128) rows_many(CoeffManyArgs A) {
    using W = uint32_t;
    __shared__ W s[4][256 + 8];
    const int row = STORE ? blockIdx.y / A.L : 0, l = STORE ? blockIdx.y % A.L : blockIdx.y;
    const int k = STORE ? 0 : blockIdx.x % A.m;
    const uint32_t lane = threadIdx.x & 31, wp = threadIdx.x >> 5, R = (STORE ? blockIdx.x : blockIdx.x / A.m) * 4 + wp;
    const PrimeConst& pk = A.pr[l];
    const W p = (W)pk.p;
    const W p2 = ntt::kp<W>(p, 2);
    const W p4 = L == 2 ? ntt::kp<W>(p, 4) : (W)0, p8 = L == 2 ? ntt::kp<W>(p, 8) : (W)0;
    const W* const w = (const W*)A.fw + (size_t)l * N;
    const W* const ws = (const W*)A.fws + (size_t)l * N;
    const size_t seg = (size_t)l * N + (size_t)R * 256 + 8 * lane;
    const bool half = STORE && ((uintptr_t)A.outs[row] & PC_COEFF_HALF);
    if (half && R >= N / 512) return;  // (whole blocks: 4 segments each)
    pdl_wait();
    auto expand = [&](int i, W(&x)[8]) {  // segment R of row i's transform
        const W* sc = (const W*)A.scratch + ((size_t)i * A.L + l) * N + (size_t)R * 256 + lane;
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = sc[32 * j];
        __syncwarp();
        coeffrows::row_pass_lz<L>(x, s[wp], w, ws, p, p2, p4, p8, R, lane);
    };
    if constexpr (STORE) {
        W x[8];
        expand(row, x);
        W* o = (W*)((uintptr_t)A.outs[row] & ~(uintptr_t)PC_COEFF_HALF) + (half ? seg - (size_t)l * (N / 2) : seg);
        store4<W>(o, x[0], x[1], x[2], x[3]);
        store4<W>(o + 4, x[4], x[5], x[6], x[7]);
    } else {
        uint64_t acc0[8], acc1[8];
        acc_load<W>(A, k, seg, acc0, acc1);
        for (int r = 0; r < A.n; ++r) {
            W x[8];
            expand(k * A.n + r, x);
            const W* c0 = (const W*)A.ct[r] + seg;
            const W* c1 = c0 + A.part_stride;
            const V4<W> u0 = ldg4<W>(c0), u1 = ldg4<W>(c0 + 4), v0 = ldg4<W>(c1), v1 = ldg4<W>(c1 + 4);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                acc0[u] += (uint64_t)x[u] * u0.v[u];
                acc0[4 + u] += (uint64_t)x[4 + u] * u1.v[u];
                acc1[u] += (uint64_t)x[u] * v0.v[u];
                acc1[4 + u] += (uint64_t)x[4 + u] * v1.v[u];
            }
            if ((r & 7) == 7) {  // products below 2^60: 8 of them and a residue fit the double word
#pragma unroll
                for (int u = 0; u < 8; ++u) acc0[u] = MM::reduce(acc0[u], pk), acc1[u] = MM::reduce(acc1[u], pk);
            }
        }
        W y0[8], y1[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) y0[u] = MM::reduce(acc0[u], pk), y1[u] = MM::reduce(acc1[u], pk);
        W* o0 = (W*)A.outs[k] + seg;
        W* o1 = o0 + A.part_stride;
        store4<W>(o0, y0[0], y0[1], y0[2], y0[3]);
        store4<W>(o0 + 4, y0[4], y0[5], y0[6], y0[7]);
        store4<W>(o1, y1[0], y1[1], y1[2], y1[3]);
        store4<W>(o1 + 4, y1[4], y1[5], y1[6], y1[7]);
    }
}

// 8 words of a stored row, limb l, from word i of its N (a multiple of 8); a half row's upper words are its lower ones mirrored
template <class W>
__device__ __forceinline__ void stored8(const void* row, int l, uint32_t i, W (&x)[8]) {
    const uintptr_t b = (uintptr_t)row;
    const bool half = b & PC_COEFF_HALF, up = half && i >= N / 2;
    const W* const p = (const W*)(b & ~(uintptr_t)PC_COEFF_HALF) + (size_t)l * (half ? N / 2 : N) + (up ? N - 8 - i : i);
    const V4<W> a = ldg4<W>(p), c = ldg4<W>(p + 4);
#pragma unroll
    for (int u = 0; u < 4; ++u) x[u] = up ? c.v[3 - u] : a.v[u], x[4 + u] = up ? a.v[3 - u] : c.v[u];
}

// the sums of stored rows: grid ((N / 2048) m, L), 8 coefficients a thread, no shared memory. LAZY (primes below 2^28): the
// products are below 2^56, so MAXT = 32 of them and a residue stay below 2^62 and are reduced once
template <class MM, bool LAZY>
__global__ void __launch_bounds__(256) dot_many(CoeffManyArgs A) {
    using W = uint32_t;
    const int l = blockIdx.y, k = blockIdx.x % A.m;
    const PrimeConst& pk = A.pr[l];
    const uint32_t i = ((blockIdx.x / A.m) * 256 + threadIdx.x) * 8;
    const size_t at = (size_t)l * N + i;
    uint64_t acc0[8], acc1[8];
    acc_load<W>(A, k, at, acc0, acc1);
    for (int r = 0; r < A.n; ++r) {
        W x[8];
        stored8<W>(A.rows[k * A.n + r], l, i, x);
        const W* c0 = (const W*)A.ct[r] + at;
        const W* c1 = c0 + A.part_stride;
        const V4<W> u0 = ldg4<W>(c0), u1 = ldg4<W>(c0 + 4), v0 = ldg4<W>(c1), v1 = ldg4<W>(c1 + 4);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            acc0[u] += (uint64_t)x[u] * u0.v[u];
            acc0[4 + u] += (uint64_t)x[4 + u] * u1.v[u];
            acc1[u] += (uint64_t)x[u] * v0.v[u];
            acc1[4 + u] += (uint64_t)x[4 + u] * v1.v[u];
        }
        if constexpr (!LAZY) {
            if ((r & 7) == 7) {
#pragma unroll
                for (int u = 0; u < 8; ++u) acc0[u] = MM::reduce(acc0[u], pk), acc1[u] = MM::reduce(acc1[u], pk);
            }
        }
    }
    W y0[8], y1[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) y0[u] = MM::reduce(acc0[u], pk), y1[u] = MM::reduce(acc1[u], pk);
    W* o0 = (W*)A.outs[k] + at;
    W* o1 = o0 + A.part_stride;
    store4<W>(o0, y0[0], y0[1], y0[2], y0[3]);
    store4<W>(o0 + 4, y0[4], y0[5], y0[6], y0[7]);
    store4<W>(o1, y1[0], y1[1], y1[2], y1[3]);
    store4<W>(o1 + 4, y1[4], y1[5], y1[6], y1[7]);
}

template <class MM, int L>
void launch_lz(const CoeffManyArgs& a, cudaStream_t s) {
    const int nr = a.op == PC_COEFF_EXPAND ? a.n : a.n * a.m;
    uint64_t b;
    memcpy(&b, &a.scale, sizeof b);
    const coeffrows::ScaleBits sb = coeffrows::scale_bits(b);
    const bool integers = tune().coeff_int && sb.ok;
    if (a.op == PC_COEFF_PIPE) {
        coeffbulk::launch_cols<L>(a, nr, integers, sb, s);
        return coeffbulk::launch_rows<MM, L>(a, s);
    }
    if (tune().coeff_bulk > 0) coeffbulk::launch_cols<L>(a, nr, integers, sb, s);
    else if (integers) cols_many<L, true><<<dim3(16, nr * a.L), 256, 0, s>>>(a, sb);
    else cols_many<L, false><<<dim3(16, nr * a.L), 256, 0, s>>>(a, sb);
    if (a.op == PC_COEFF_EXPAND) ntt::launch_pdl_t(rows_many<MM, L, true>, dim3(64, nr * a.L), 128, s, a);
    else if (tune().coeff_bulk_rows > 0) coeffbulk::launch_rows<MM, L>(a, s);
    else ntt::launch_pdl_t(rows_many<MM, L, false>, dim3(64 * a.m, a.L), 128, s, a);
}

template <class W, class MM>
int launch(const CoeffManyArgs* a, cudaStream_t s) {
    const bool store = a->op == PC_COEFF_EXPAND, dot = a->op == PC_COEFF_DOT;
    if (a->op < 0 || a->op > PC_COEFF_PIPE || a->L < 1 || a->L > PC_COEFF_MAXL || a->n < 1 || a->m < 1) return -1;
    if (store ? a->m != 1 || a->n > PC_COEFF_MAXR : a->n > PC_COEFF_MAXT || a->n * a->m > PC_COEFF_MAXR) return -1;
    if ((!dot && (!a->scratch || !a->fw || !a->fws)) || !a->pr) return -2;
    for (int i = 0; i < a->n * a->m; ++i)
        if (!a->rows[i]) return -2;
    for (int i = 0; i < (store ? a->n : a->m); ++i)
        if (!a->outs[i]) return -2;
    for (int i = 0; i < a->n && !store; ++i)
        if (!a->ct[i]) return -2;
    if constexpr (sizeof(W) == 4) {
        if (launch_fp(*a, s)) return (int)cudaGetLastError();
        if (a->lazy > 0) {
            if (dot && a->lazy >= 2 && tune().coeff_dot) dot_many<MM, true><<<dim3(N / 2048 * a->m, a->L), 256, 0, s>>>(*a);
            else if (dot) dot_many<MM, false><<<dim3(N / 2048 * a->m, a->L), 256, 0, s>>>(*a);
            else if (a->lazy >= 2) launch_lz<MM, 2>(*a, s);
            else launch_lz<MM, 1>(*a, s);
            return (int)cudaGetLastError();
        }
    }
    if (a->op != PC_COEFF_SUM && a->op != PC_COEFF_PIPE) return -3;  // stored rows: u32 words, primes below 2^30
    for (int k = 0; k < a->m; ++k) {
        CoeffArgs c{};
        c.scratch = a->scratch, c.out = a->outs[k], c.fw = a->fw, c.fws = a->fws, c.pr = a->pr, c.overflow = a->overflow;
        c.part_stride = a->part_stride, c.scale = a->scale, c.n = a->n, c.L = a->L, c.accumulate = a->accumulate;
        c.pad = 1;  // no room past the rows for the two-pass rounding
        for (int r = 0; r < a->n; ++r) c.rows[r] = (const float*)a->rows[k * a->n + r], c.ct[r] = a->ct[r];
        const int rc = coeffrows::launch<W, MM>(&c, s);
        if (rc) return rc;
    }
    return 0;
}
}  // namespace coeffmany
}  // namespace pc
