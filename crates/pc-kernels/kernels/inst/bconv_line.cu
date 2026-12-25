// The short launches' conversion (bconv_line.cuh), alone in its file: beside the other conversion kernels, whose shared
// variables it uses, it would change their machine code.
#include <cuda_runtime.h>
#include "../bconv_line.cuh"

using namespace pc;
using namespace pc::bconv;
using MM = Barrett64<uint32_t>;
extern "C" __attribute__((visibility("hidden"))) int pc_bconv_line(const BconvArgs* a, int line, int tab, int gx, int gy, cudaStream_t s) {
    if (!line && !tab) return -2;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t c = {};
    c.gridDim = dim3(gx, gy, a->njobs), c.blockDim = dim3(TCX), c.stream = s, c.attrs = at, c.numAttrs = 1;
    auto* const k = line && tab ? bconv_line_kernel<MM, true, true> : line ? bconv_line_kernel<MM, true, false> : bconv_line_kernel<MM, false, true>;
    cudaLaunchKernelEx(&c, k, (const uint32_t*)a->src, (uint32_t*)a->dst, a->jobs, (const uint32_t*)a->pool, a->pr);
    return (int)cudaGetLastError();
}
