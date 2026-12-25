// Asynchronous bulk copies from global to shared memory and the mbarriers that count their bytes (sm_90 and later; empty before:
// the launchers ask for card_arch() >= 90). Addresses and sizes are multiples of 16 bytes.
#pragma once
#include "arith.cuh"

namespace pc {
namespace bulk {
__device__ __forceinline__ void mb_init(uint32_t mb) {
#if __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(mb) : "memory");
#endif
}
// the phase completes when `bytes` more bytes have landed
__device__ __forceinline__ void mb_expect(uint32_t mb, uint32_t bytes) {
#if __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(mb), "r"(bytes) : "memory");
#endif
}
__device__ __forceinline__ void mb_wait(uint32_t mb, uint32_t parity) {
#if __CUDA_ARCH__ >= 900
    uint32_t ok;
    do {
        asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n\t}"
                     : "=r"(ok) : "r"(mb), "r"(parity) : "memory");
    } while (!ok);
#endif
}
__device__ __forceinline__ void bulk_n(uint32_t dst, const void* src, uint32_t n, uint32_t mb) {
#if __CUDA_ARCH__ >= 1000
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 ::"r"(dst), "l"(src), "r"(n), "r"(mb) : "memory");
#elif __CUDA_ARCH__ >= 900
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 ::"r"(dst), "l"(src), "r"(n), "r"(mb) : "memory");
#endif
}
}  // namespace bulk
}  // namespace pc
