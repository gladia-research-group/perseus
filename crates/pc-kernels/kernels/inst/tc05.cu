// The tcgen05 conversion (bconv_tc05.cuh), alone in its file: build.rs and bench/build.sh compile it for sm_100a where the rest is
// compiled for sm_100. The other targets get an empty kernel that is never launched, so that every card finds an image.
#include <cuda_runtime.h>
#include "../bconv_tc05.cuh"

using namespace pc;
using namespace pc::bconv;
extern "C" __attribute__((visibility("hidden"))) int pc_bconv_tc05(const BconvArgs* a, int most, cudaStream_t s) {
    if (card_arch() != 100) return -2;  // sm_103 has no INT8 tcgen05
    const Tune& tn = tune();
    const int sms = num_sms();
    most = max(4, min(T5G, most)) & ~3;
    const T5Grid g = t5_grid(a->max_tgt, a->njobs, most, sms);
    // no more blocks on an SM than tensor memory serves: the others would sit in the allocation
    const SmLimits lim{sms, 32, 64, 65536, 228};
    static thread_local int seen = -1, fixed = 0;
    int d = 0;
    cudaGetDevice(&d);
    if (seen != d) {
        cudaFuncAttributes fa{};
        if (cudaFuncGetAttributes(&fa, bconv_tc05_kernel) != cudaSuccess || cudaFuncSetAttribute(bconv_tc05_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 120 * 1024) != cudaSuccess) {
            cudaGetLastError();
            return -2;  // no image for this card
        }
        fixed = (int)fa.sharedSizeBytes, seen = d;
    }
    const int need = spread_bytes(lim, (long)g.x * g.y * a->njobs, T5X, 64, fixed);
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    at[1].id = cudaLaunchAttributePreferredSharedMemoryCarveout;
    at[1].val.sharedMemCarveout = 100;
    cudaLaunchConfig_t c = {};
    c.gridDim = dim3(g.x, g.y, a->njobs), c.blockDim = dim3(T5X), c.stream = s, c.attrs = at;
    c.dynamicSmemBytes = need ? min(need - fixed, 120 * 1024 - 1) & ~15 : 0;
    c.numAttrs = tn.carveout > 0 || tn.carve_dep > 0 ? 1 : 2;
    cudaLaunchKernelEx(&c, bconv_tc05_kernel, (const uint32_t*)a->src, (uint32_t*)a->dst, a->jobs, (const uint32_t*)a->pool, a->pr);
    return (int)cudaGetLastError();
}
