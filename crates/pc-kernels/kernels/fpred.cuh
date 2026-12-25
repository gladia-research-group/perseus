// Key dots, fused stages and tensors with the final reduction of their 64-bit sums in doubles (PC_TUNE_FP_RED, sm_100
// only). A term is one 32 x 32 + 64 multiply-add and stays in integers: neither factor is a constant, so doubles would need
// both converted. The reduction is what costs: about 37 instructions a word through the two Shoup halves (arith.cuh,
// `split`), about 7 in doubles (ntt::fp_red64), exact for every 64-bit sum. Same kernels, another ModMul, same words.
#pragma once
#include "arith.cuh"
#include "cts.cuh"
#include "em.cuh"
#include "ks.cuh"
#include "ntt.cuh"  // and ntt_fp.cuh
#include "tune.cuh"

namespace pc {
struct BarrettFp {
    static constexpr uint32_t KIND = 0;
    __device__ __forceinline__ static uint32_t reduce(uint64_t x, const PrimeConst& c) { return ntt::fp_red64(x, ntt::FpPrime(c)); }
    __device__ __forceinline__ static uint32_t mul(uint32_t a, uint32_t b, const PrimeConst& c) { return reduce((uint64_t)a * b, c); }
};
namespace fpred {
template <class W, class MM>
constexpr bool HAS = false;
template <>
constexpr bool HAS<uint32_t, Barrett64<uint32_t>> = true;
#define PC_FPRED(NAME, ARGS, CALL)                                  \
    template <class W, class MM>                                    \
    int NAME(const ARGS* a, cudaStream_t s) {                       \
        if constexpr (HAS<W, MM>)                                   \
            if (tune().fp_red && fp64_full()) return CALL<W, BarrettFp>(a, s); \
        return CALL<W, MM>(a, s);                                   \
    }
PC_FPRED(dot, KsArgs, ks::dot_l)
PC_FPRED(key, KsKeyArgs, ks::key_l)
PC_FPRED(regen, KsRegenArgs, ks::regen_l)
PC_FPRED(stage, CtsArgs, cts::launch)
PC_FPRED(stage_regen, CtsRegenArgs, cts::launch_regen)
PC_FPRED(tensor, TensorArgs, em::tensor_l)
PC_FPRED(tensor_sum, TensorSumArgs, em::tensor_sum_l)
#undef PC_FPRED
}  // namespace fpred
}  // namespace pc
