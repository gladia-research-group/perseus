// ring.cuh: the forward row pass with its output step (row256's, bfly.cuh) as persistent blocks with a ring in shared memory, as a
// probe (kbench "ring", bench/emu/ring.cpp). A block takes a run of chunks of RB rows (row group major, limb minor, so that the
// limbs of one prime follow each other on the same rows: their twiddles come from L1); each chunk's words and output-step x arrive
// by bulk copies (a row each, 1088-byte pitch: the warp's two rows on other banks) DEPTH chunks ahead; a chunk is read into
// registers at once and its stage asked for again before the butterflies (so DEPTH chunks are on their way while one computes),
// 16 threads a row (row256's: 16 words a thread, four stages, a transpose, four stages), a second transpose back to words
// q + 16 j, (v - x) s, stored as 64-byte runs (whole sectors). XG: v not through the ring but read from global memory (64-byte
// runs) as the chunk starts, so that half the shared memory, and more blocks a multiprocessor, keep the same words on their way.
// MODE: 0 all; 1 arithmetic and twiddles only (no ring, nothing stored); 2 data only (as row256's: the ring, the twiddles, the transposes and the stores; no butterfly). D: 0 lazy Shoup,
// 2 today's float. Not used by the library.
#pragma once
#include "bfly.cuh"
#ifdef __CUDACC__
#include "../kernels/bulk.cuh"
#endif

namespace pc {
namespace bfly {
constexpr u32 RPITCH = 272;  // words between staged rows
template <int RB, int DEPTH, bool XG = false>
constexpr u32 ring_smem() { return (u32)((XG ? 1 : 2) * DEPTH * RB * RPITCH * 4 + RB * 272 * 4 + 8 * DEPTH); }
__device__ __forceinline__ u32 ring_sa(const void* p) { return (u32)__cvta_generic_to_shared(p); }
template <int D, int MODE, int RB, int DEPTH, bool XG = false>
__global__ void __launch_bounds__(16 * RB) ring256(R256 A, u32 m) {
    static_assert(D == 0 || D == 2, "ring256: designs 0 and 2");
#ifdef __CUDACC__
    extern __shared__ __align__(128) u32 ring_dsm[];
    u32* const sm0 = ring_dsm;
#else
    u32* const sm0 = (u32*)run_smem;  // bench/emu/ring.cpp
#endif
    u32* const sw = sm0;                              // DEPTH stages of RB rows: the words
    u32* const sx = sm0 + DEPTH * RB * RPITCH;        // ... the output step's v (not XG)
    u32* const st = sm0 + (XG ? 1 : 2) * DEPTH * RB * RPITCH;  // the transposes, RB x 272
    uint64_t* const mb = (uint64_t*)(st + RB * 272);  // DEPTH mbarriers
    constexpr bool LD = MODE != 1;
    const u32 q = threadIdx.x & 15, rr = threadIdx.x >> 4;
    const u32 nch = m * (256 / RB);
    const u32 c0 = (u32)((u64)blockIdx.x * nch / gridDim.x), c1 = (u32)((u64)(blockIdx.x + 1) * nch / gridDim.x);
    auto ask = [&](u32 c, int s) {  // thread 0: chunk c into stage s
        const size_t g = (size_t)(c % m) * N + (c / m) * RB * 256;
        const u32 b = ring_sa(mb + s);
        bulk::mb_expect(b, (XG ? 1 : 2) * RB * 1024);
#pragma unroll 1
        for (int r = 0; r < RB; ++r) {
            bulk::bulk_n(ring_sa(sw + (s * RB + r) * RPITCH), A.base + g + r * 256, 1024, b);
            if constexpr (!XG) bulk::bulk_n(ring_sa(sx + (s * RB + r) * RPITCH), A.ex + g + r * 256, 1024, b);
        }
    };
    if constexpr (LD) {
        if (threadIdx.x == 0) {
            for (int s = 0; s < DEPTH; ++s) bulk::mb_init(ring_sa(mb + s));
            for (int s = 0; s < DEPTH; ++s)
                if (c0 + s < c1) ask(c0 + s, s);
        }
        __syncthreads();
    }
    u32 acc = 0;
#pragma unroll 1
    for (u32 c = c0; c < c1; ++c) {
        const u32 k = c - c0;
        const int s = (int)(k % DEPTH);
        const u32 limb = c % m, R = (c / m) * RB + rr;
        const int pid = A.rprime[limb];
        const ntt::FpPrime P(A.pr[pid]);
        const u32 p = P.p;
        const u32 p2 = ntt::kp<u32>(p, 2), p4 = ntt::kp<u32>(p, 4), p8 = ntt::kp<u32>(p, 8);
        const double pd = (double)p;
        const size_t tb = (size_t)pid * N;
        const size_t row = (size_t)limb * N + R * 256;
        const u32 off = D == 0 ? 0u : p8;
        u32 x[16], v[16];
        if constexpr (LD) {
            if constexpr (XG) {
#pragma unroll
                for (int j = 0; j < 16; ++j) v[j] = __ldg(A.ex + row + q + 16 * j);
            }
            bulk::mb_wait(ring_sa(mb + s), (k / DEPTH) & 1);
            const u32* const wr = sw + (s * RB + rr) * RPITCH;
            const u32* const xr = sx + (s * RB + rr) * RPITCH;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                x[j] = wr[q + 16 * j] + off;
                if constexpr (!XG) v[j] = xr[q + 16 * j];
            }
            __syncthreads();  // stage s read by all: ask for its next chunk before the butterflies
            if (threadIdx.x == 0 && c + DEPTH < c1) ask(c + DEPTH, s);
        } else {
#pragma unroll
            for (int j = 0; j < 16; ++j) x[j] = (((u32)row + q + 16 * j) * 0x9E3779B1u >> 5) + off, v[j] = 0;
        }
        r_stages<D, MODE, 0>(x, A, tb, R, 0, P, p2, p8, pd);
        u32* const t = st + rr * 272;
        __syncwarp();  // the last chunk's transpose read
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const u32 e = q + 16 * j;
            t[e + (e >> 4)] = x[j];
        }
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const u32 e = 16 * q + i;
            x[i] = t[e + (e >> 4)];
        }
        r_stages<D, MODE, 4>(x, A, tb, R, q, P, p2, p8, pd);
        u32 o[16];
        if constexpr (MODE == 2) {
#pragma unroll
            for (int i = 0; i < 16; ++i) o[i] = x[i];
        } else {
            const double cr = ntt::fp_red_c<0>(P);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                if constexpr (D == 0) o[i] = ntt::canon_sub<2>(x[i], p, p2, p4, p8);
                else o[i] = ntt::fp_canon(ntt::fp_red<0>(x[i], P, cr), p);
            }
        }
        if constexpr (MODE == 1) {
#pragma unroll
            for (int i = 0; i < 16; ++i) acc ^= o[i];
            continue;
        }
        // back to words q + 16 j, as v and the stores
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const u32 e = 16 * q + i;
            t[e + (e >> 4)] = o[i];
        }
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const u32 e = q + 16 * j;
            o[j] = t[e + (e >> 4)];
        }
        const u32 sc = A.es[pid], scs = A.ess[pid];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const u32 d = v[j] + p - o[j];  // in (0, 2p): (v - x) s, as the library's output step 1
            u32 r;
            if constexpr (MODE == 2) r = d ^ sc ^ scs;
            else {
                const u32 tt = d * sc - __umulhi(d, scs) * p;  // in [0, 2p)
                r = min(tt, tt - p);
            }
            A.out[row + q + 16 * j] = r;
        }
    }
    if constexpr (MODE == 1)
        if (acc == 0xFFFFFFFFu) A.out[0] = acc;  // never: keeps the work
}
}  // namespace bfly
}  // namespace pc
