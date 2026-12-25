// round(f * scale) of a weight coefficient without FP64 (sm_120 runs FP64 at 1/64 of the FP32 rate): the integers of the
// double expression, both of its roundings included. Host-compilable: bench/round_check.cpp compares it with the FPU.
#pragma once
#include <cstdint>
#ifdef __CUDACC__
#define PC_HD __host__ __device__ __forceinline__
#else
#define PC_HD inline
#endif

namespace pc {
namespace coeffrows {
// v / 2^s to the nearest integer, ties to even; 1 <= s <= 63
PC_HD uint64_t shr_even(uint64_t v, uint32_t s) {
    const uint64_t q = v >> s, r = v << (64 - s), h = 1ull << 63;
    return q + (uint64_t)(r > h || (r == h && (q & 1)));
}

// A double scale as the integer path takes it: 2^(e - 1075) m, m in [2^52, 2^53). `ok`: positive, in [2^-100, 2^100] (a
// denormal float times it rounds to 0).
struct ScaleBits {
    uint64_t m;
    int32_t e;
    int32_t ok;
};
PC_HD ScaleBits scale_bits(uint64_t b) {
    ScaleBits s;
    s.m = (b & ((1ull << 52) - 1)) | (1ull << 52);
    s.e = (int32_t)(b >> 52);  // the sign bit of a negative scale lands above every accepted exponent
    s.ok = s.e >= 1023 - 100 && s.e <= 1023 + 100;
    return s;
}

// |rint((double)f * scale)| for the float of bits `b`, 2^62 and *clamped = 1 from 9.2e18 on (and for inf, NaN). The sign is
// the float's, except that a NaN counts as positive.
PC_HD uint64_t round_mag(uint32_t b, uint64_t sm, int32_t se, int* clamped) {
    const uint32_t ef = (b >> 23) & 255u;
    *clamped = 0;
    if (ef == 0) return 0;
    if (ef == 255u) {
        *clamped = 1;
        return 1ull << 62;
    }
    // the product of the significands, 24 x 53 bits, below 2^77: hi 2^32 + lo
    const uint32_t mf = (b & 0x7fffffu) | 0x800000u;
    const uint64_t t0 = (uint64_t)mf * (uint32_t)sm;
    const uint64_t hi = (uint64_t)mf * (uint32_t)(sm >> 32) + (t0 >> 32);  // in [2^43, 2^45)
    const uint32_t lo = (uint32_t)t0;
    // the double product: 53 bits, ties to even; 23 or 24 bits go
    const uint32_t d = 23u + (uint32_t)(hi >> 44);
    uint64_t q = (hi << (32 - d)) | (lo >> d);
    const uint32_t r = lo << (32 - d);
    q += (uint64_t)(r > 0x80000000u || (r == 0x80000000u && (q & 1)));  // up to 2^53
    // value = q 2^k
    const int32_t k = (int32_t)ef - 150 + se - 1075 + (int32_t)d;
    if (k >= 0) {
        if (k > 10 || (q << k) >= 9200000000000000000ull) {
            *clamped = 1;
            return 1ull << 62;
        }
        return q << k;
    }
    return k < -54 ? 0 : shr_even(q, (uint32_t)-k);
}
}  // namespace coeffrows
}  // namespace pc
