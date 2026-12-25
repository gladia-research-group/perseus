// abl.cuh: kbench "abl", what row256's "data only" (bfly.cuh: stages 9-16 and the output step with every butterfly replaced by
// an exclusive or of its twiddle) has that mem's kernels do not, one ingredient at a time. Timing only: the words are a mix of
// everything read, never compared; every load feeds a store (check the machine code: kbench prints nothing of it, see
// ring/sass.sh). One block of RB rows, TPR threads a row (16: 16 words a thread, row256's; 32: 8 words), grid (256 / RB, limbs).
// Flags F:
//   T1   the twiddle loads of the first four stages (stage g: 2^g twiddles a row, the same word for the row's 16 threads)
//   T2   ... of the second four (thread q, stage 4 + g: twiddles q 2^g + k, k < 2^g: lanes 2^g words apart, up to 16 sectors a
//        load instruction); T2U the same words, unstrided (k 16 + q: lanes on consecutive words)
//   WS   every twiddle with its Shoup companion, from the second table (design 0)
//   TR   the transpose through shared memory between the halves (row256's padding e + e / 16): the thread then holds words
//        16 q + i, and v and the stores go by four 16-byte accesses 64 bytes apart (half sectors, row256's), or by two 256-bit
//        ones (V8, whole sectors), or after a second transpose back (TRB) as 4-byte accesses of 64-byte runs (ring.cuh's)
//   XV   the output step's v read (else the words alone stored)
//   NOSYNC  no __syncwarp around the transposes (words wrong, timing only)
// Without TR the words go as row256's loads: 4-byte, words q + TPR j, whole sectors, in and out.
#pragma once
#include "bfly.cuh"

namespace pc {
namespace bfly {
enum : int { AB_T1 = 1, AB_T2 = 2, AB_T2U = 4, AB_WS = 8, AB_TR = 16, AB_TRB = 32, AB_V8 = 64, AB_XV = 128, AB_NOSYNC = 256 };
template <int F, int TPR, int RB, int MINB, int TAG = 0>
__global__ void __launch_bounds__(TPR * RB, MINB) abl(R256 A) {
    constexpr int NW = 256 / TPR;
    static_assert(TPR == 16 || !(F & (AB_T1 | AB_T2 | AB_T2U | AB_TR)), "abl: twiddles and transposes in row256's layout only");
    __shared__ u32 sm[(F & AB_TR) ? RB : 1][272];
    const u32 q = threadIdx.x % TPR, rr = threadIdx.x / TPR, R = blockIdx.x * RB + rr;
    const int limb = blockIdx.y;
    const int pid = A.rprime[limb];
    const size_t tb = (size_t)pid * N;
    const size_t row = (size_t)limb * N + R * 256;
    u32 x[NW];
#pragma unroll
    for (int j = 0; j < NW; ++j) x[j] = A.base[row + q + TPR * j];
    auto tw = [&](u32 i) {
        u32 t = ldt(A.fw + tb + i);
        if constexpr ((F & AB_WS) != 0) t ^= ldt(A.fws + tb + i);
        return t;
    };
    constexpr bool SY = !(F & AB_NOSYNC);
    if constexpr ((F & AB_T1) != 0) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int h = 8 >> g;
#pragma unroll
            for (int k = 0; k < (1 << g); ++k) {
                const u32 t = tw(tw_at(R, g, k));
#pragma unroll
                for (int e = 0; e < h; ++e) x[2 * h * k + e] ^= t;
            }
        }
    }
    u32* const s = sm[(F & AB_TR) ? rr : 0];
    if constexpr ((F & AB_TR) != 0) {
        if constexpr (SY) __syncwarp();
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const u32 e = q + 16 * j;
            s[e + (e >> 4)] = x[j];
        }
        if constexpr (SY) __syncwarp();
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const u32 e = 16 * q + i;
            x[i] = s[e + (e >> 4)];
        }
    }
    if constexpr ((F & (AB_T2 | AB_T2U)) != 0) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int h = 8 >> g;
#pragma unroll
            for (int k = 0; k < (1 << g); ++k) {
                const u32 t = tw(tw_at(R, 4 + g, (F & AB_T2U) ? 16 * k + q : (q << g) + k));
#pragma unroll
                for (int e = 0; e < h; ++e) x[2 * h * k + e] ^= t;
            }
        }
    }
    if constexpr ((F & AB_TR) != 0 && (F & AB_TRB) != 0) {
        if constexpr (SY) __syncwarp();
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const u32 e = 16 * q + i;
            s[e + (e >> 4)] = x[i];
        }
        if constexpr (SY) __syncwarp();
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const u32 e = q + 16 * j;
            x[j] = s[e + (e >> 4)];
        }
    }
    constexpr bool L16 = (F & AB_TR) != 0 && (F & AB_TRB) == 0;  // the thread's words are 16 q + i
    if constexpr (L16) {
        u32* const o = A.out + row + 16 * q;
        const u32* const v = A.ex + row + 16 * q;
        if constexpr ((F & AB_V8) != 0) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                u32 y[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) y[k] = x[8 * c + k];
                if constexpr ((F & AB_XV) != 0) {
                    u32 vv[8];
                    ntt::ld8w(v + 8 * c, vv);
#pragma unroll
                    for (int k = 0; k < 8; ++k) y[k] ^= vv[k];
                }
                ntt::st8w(o + 8 * c, y);
            }
        } else {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint4 y = make_uint4(x[4 * c], x[4 * c + 1], x[4 * c + 2], x[4 * c + 3]);
                if constexpr ((F & AB_XV) != 0) {
                    const uint4 vv = __ldg((const uint4*)v + c);
                    y.x ^= vv.x, y.y ^= vv.y, y.z ^= vv.z, y.w ^= vv.w;
                }
                ((uint4*)o)[c] = y;
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < NW; ++j) {
            u32 y = x[j];
            if constexpr ((F & AB_XV) != 0) y ^= __ldg(A.ex + row + q + TPR * j);
            A.out[row + q + TPR * j] = y;
        }
    }
}
}  // namespace bfly
}  // namespace pc
