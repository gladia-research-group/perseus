// The short launches' conversion with its loads in one round (bconv_quick.cuh), alone in its file as inst/bconv_line.cu is.
#include <cuda_runtime.h>
#include "../bconv_quick.cuh"

using namespace pc;
using namespace pc::bconv;
extern "C" __attribute__((visibility("hidden"))) int pc_bconv_quick(const BconvArgs* a, int fp, int gx, int gy, cudaStream_t s) {
    if (!a->hjobs || a->njobs > QJ) return -2;
    QuickJobs q = {};
    q.fill = fp >> 3 & 1;
    if (!fp64_full()) fp &= ~3;  // the doubles' variants: sm_100 only; the filled grid of a flag 8 stays
    for (int i = 0; i < a->njobs; ++i) q.jobs[i] = a->hjobs[i], q.per[i] = (((int)a->hjobs[i].ntgt + gy - 1) / gy + 3) & ~3;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t c = {};
    c.gridDim = dim3(gx, gy, a->njobs), c.blockDim = dim3(TCX), c.stream = s, c.attrs = at, c.numAttrs = 1;
    auto* const k = (fp & 3) == 3 ? bconv_quick_kernel<3> : fp & 2 ? bconv_quick_kernel<2> : fp & 1 ? bconv_quick_kernel<1> : bconv_quick_kernel<0>;
    cudaLaunchKernelEx(&c, k, (const uint32_t*)a->src, (uint32_t*)a->dst, (const uint32_t*)a->pool, q);
    return (int)cudaGetLastError();
}
