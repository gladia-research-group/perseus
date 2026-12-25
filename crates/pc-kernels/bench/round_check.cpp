// round_check [millions of random floats per scale, default 200]: coeffround.cuh's integer rounding against the FPU's
// rint((double)f * scale), sign, clamp and count included: every class of float, exact ties, the clamp bound's neighbours.
//   g++ -O2 -fopenmp round_check.cpp -o round_check
#include "../kernels/coeffround.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
using namespace pc::coeffrows;
template <class A, class B> static A bits(B b) { A a; static_assert(sizeof a == sizeof b, ""); memcpy(&a, &b, sizeof a); return a; }
static bool same(uint32_t b, double scale, const ScaleBits& s) {
    const float f = bits<float>(b);
    const double x = (double)f * scale;
    long long m; int c = 0;
    if (std::fabs(x) < 9.2e18) m = (long long)std::nearbyint(x); else m = x < 0 ? -(1ll << 62) : (1ll << 62), c = 1;
    int c2; const uint64_t a = round_mag(b, s.m, s.e, &c2);
    const bool neg = (b >> 31) && !std::isnan(f);
    return c == c2 && m == (neg ? -(long long)a : (long long)a);
}
int main(int ac, char** av) {
    const long long M = (ac > 1 ? atoll(av[1]) : 200) * 1000000ll;
    const double scales[] = {1.0, 1.3e13, std::ldexp(1.0, 30), std::ldexp(1.0, 53) * 1.6180339887, std::ldexp(1.0, 44) * 1.10957, std::ldexp(1.0, 36), std::ldexp(1.0, 54) * 0.99999999999999989, std::ldexp(1.0, 41) * 1.0000000000000002, 3.0, std::ldexp(1.7, 62), std::ldexp(1.7, -20), std::ldexp(1.3, 99)};
    long long bad = 0, n = 0;
    for (double sc : scales) {
        const ScaleBits s = scale_bits(bits<uint64_t>(sc));
        if (!s.ok) { printf("scale %g refused\n", sc); return 1; }
#pragma omp parallel for reduction(+ : bad, n)
        for (long long i = 0; i < M; ++i) {
            uint64_t z = (uint64_t)i * 0x9E3779B97F4A7C15ull + bits<uint64_t>(sc);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; z ^= z >> 31;
            uint32_t b;
            switch (i & 7) {
                case 0: b = (uint32_t)z; break;                                                                       // any float
                case 1: b = bits<uint32_t>((float)(((double)(z >> 42) + 0.5) / sc)); break;                             // near ties
                case 2: b = bits<uint32_t>((float)(9.2e18 / sc)) + (uint32_t)(z % 64) - 32; break;                      // the clamp bound
                case 3: b = bits<uint32_t>((float)(0.5 / sc)) + (uint32_t)(z % 64) - 32; break;                         // around one half
                default: b = bits<uint32_t>((float)(((double)(z >> 11) / 9007199254740992.0 * 2 - 1) * std::ldexp(1.0, (int)(z & 63)) / sc));
            }
            if (i & 8) b ^= 0x80000000u;
            bad += !same(b, sc, s); ++n;
        }
        for (uint32_t b : {0u, 1u, 0x7fffffu, 0x800000u, 0x7f7fffffu, 0x7f800000u, 0x7fc00000u, 0x7f800001u})
            for (uint32_t g : {0u, 0x80000000u}) bad += !same(b | g, sc, s), ++n;
    }
    // every float at one scale of the decode's size
    const double sc = std::ldexp(1.2345678901234567, 53);
    const ScaleBits s = scale_bits(bits<uint64_t>(sc));
#pragma omp parallel for reduction(+ : bad, n)
    for (long long b = 0; b < (1ll << 32); ++b) bad += !same((uint32_t)b, sc, s), ++n;
    printf("%lld roundings compared, %lld differ\n", n, bad);
    return bad != 0;
}
