// Every kernel launch of this crate goes through here: build.rs (and bench/build.sh) rename the launch calls of the kernel
// objects to pc_hook_*. With PC_TUNE_CARVEOUT = 0 and PC_TUNE_PDL = 1 (the defaults) a launch passes through unchanged.
// PC_TUNE_CARVEOUT = <percent> asks for one shared memory / L1 split for every kernel. A launch whose split differs from the
// running kernel's makes the card finish and re-split first ("may insert a device-side synchronization point",
// cudaFuncSetCacheConfig); on sm_100 the 16-column NTT passes run at 164 KB between kernels at 132 KB, on sm_120 the whole
// chain runs at 100 KB. PC_TUNE_SPREAD = 1, 2 gives the blocks of short dependent launches unused shared memory, so that they
// lie on all SMs (tune.cuh, `spread_bytes`). PC_TUNE_CARVE_DEP asks the same of dependent launches only. A hint per launch: device code, words and results do not depend on it.
#include <cuda_runtime.h>
#include <atomic>
#include <map>
#include <mutex>
#include <set>
#include "../bconv_table.cuh"
#include "../tune.cuh"

namespace {
// a kernel's registers and shared memory, and the limits of the device it runs on; the block size opted in once
struct Fn {
    int regs = 0, shared = 0, most = 0;  // most: dynamic shared memory opted in (0: none, no spreading)
    pc::SmLimits lim{};
};
const Fn& fn_of(const void* f) {
    static thread_local std::map<std::pair<const void*, int>, Fn> seen;
    int d = 0;
    cudaGetDevice(&d);
    auto [it, fresh] = seen.try_emplace({f, d});
    if (!fresh) return it->second;
    Fn& k = it->second;
    const int arch = pc::card_arch();
    cudaFuncAttributes a{};
    int sms = 0, opt = 0;
    if ((arch != 100 && arch != 120) || cudaFuncGetAttributes(&a, f) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, d) != cudaSuccess ||
        cudaDeviceGetAttribute(&opt, cudaDevAttrMaxSharedMemoryPerBlockOptin, d) != cudaSuccess)
        return k;
    k.lim = arch == 100 ? pc::SmLimits{sms, 32, 64, 65536, 228} : pc::SmLimits{sms, 24, 48, 65536, 100};
    k.regs = a.numRegs, k.shared = (int)a.sharedSizeBytes;
    const int m = min(opt, k.lim.split_kb * 512 + 1024) - k.shared;  // depth 1 needs the most: half the split
    if (m > 0 && cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, max(m, 48 * 1024)) == cudaSuccess) k.most = m;
    return k;
}
// the dynamic shared memory that spreads a dependent launch, and its split as a share of the card's largest; 0: as it is
int spread(const cudaLaunchConfig_t* c, const void* f, int& pct) {
    const int mode = pc::tune().spread, threads = (int)(c->blockDim.x * c->blockDim.y * c->blockDim.z);
    if (mode <= 0 || (mode == 1 && threads < 256) || c->dynamicSmemBytes) return 0;  // a kernel with its own dynamic memory set its own bound
    const Fn& k = fn_of(f);
    if (!k.most) return 0;
    const int top = k.lim.split_kb, kb = pc::tune().spread_kb;
    pc::SmLimits lim = k.lim;
    if (kb > 0 && kb < top) lim.split_kb = kb;
    const int b = pc::spread_bytes(lim, (long)c->gridDim.x * c->gridDim.y * c->gridDim.z, threads, k.regs, k.shared);
    if (!b || b - k.shared > k.most) return 0;
    pct = (lim.split_kb * 100 + top - 1) / top;
    return b - k.shared;
}
// PC_PDL_STRICT: the streams whose last item is no kernel; their next launch is plain (pc-cuda `ON_OTHER`)
std::atomic<bool> strict{false};
std::mutex strict_m;
std::set<cudaStream_t> strict_s;
bool plain_next(cudaStream_t s) {
    if (!strict.load(std::memory_order_relaxed)) return false;
    std::lock_guard<std::mutex> g(strict_m);
    return strict_s.erase(s) > 0;
}
}  // namespace
// a conversion job's table (bconv_table.cuh) for the driver's plans: its u32 words, and the words themselves
extern "C" long pc_bconv_table_words(int nt) { return pc::bconv::table_words(nt); }
extern "C" void pc_bconv_table(const uint32_t* job_pool, int ns, int nt, int exact, int prescaled, const uint64_t* primes, uint32_t* out) {
    pc::bconv::make_table(job_pool, ns, nt, exact != 0, prescaled != 0, primes, out);
}
extern "C" void pc_launch_plain_next(cudaStream_t s) {
    std::lock_guard<std::mutex> g(strict_m);
    strict_s.insert(s);
    strict = true;
}

extern "C" __attribute__((visibility("hidden"))) cudaError_t pc_hook_launch_ex(const cudaLaunchConfig_t* c, const void* f, void** args) {
    int carve = pc::tune().carveout;
    bool dep = false;
    for (unsigned i = 0; i < c->numAttrs; ++i) dep |= c->attrs[i].id == cudaLaunchAttributeProgrammaticStreamSerialization;
    if (carve <= 0 && pc::tune().carve_dep > 0 && dep) carve = pc::tune().carve_dep;
    const int from = pc::tune().pdl;
    const bool plain = plain_next(c->stream), pdl = !plain && (from == 1 || (from > 1 && (int)c->gridDim.y >= from));
    int pct = 0;
    const int pad = dep && pdl ? spread(c, f, pct) : 0;
    if (pad) carve = pct;
    if (carve <= 0 && pdl) return cudaLaunchKernelExC(c, f, args);
    constexpr unsigned MAXA = 8;
    if (c->numAttrs >= MAXA) return cudaErrorInvalidValue;
    cudaLaunchAttribute at[MAXA];
    cudaLaunchConfig_t d = *c;
    d.numAttrs = 0;
    if (pad) d.dynamicSmemBytes = pad;
    for (unsigned i = 0; i < c->numAttrs; ++i)
        if (pdl || c->attrs[i].id != cudaLaunchAttributeProgrammaticStreamSerialization) at[d.numAttrs++] = c->attrs[i];
    if (carve > 0) {
        at[d.numAttrs].id = cudaLaunchAttributePreferredSharedMemoryCarveout;
        at[d.numAttrs++].val.sharedMemCarveout = (unsigned)(carve > 100 ? 100 : carve);
    }
    d.attrs = at;
    return cudaLaunchKernelExC(&d, f, args);
}

extern "C" __attribute__((visibility("hidden"))) cudaError_t pc_hook_launch(cudaKernel_t k, dim3 g, dim3 b, void** args, size_t smem, cudaStream_t s) {
    if (pc::tune().carveout <= 0 && !pc::dep_launch) {
        plain_next(s);
        return __cudaLaunchKernel(k, g, b, args, smem, s);
    }
    cudaLaunchConfig_t c = {};
    c.gridDim = g, c.blockDim = b, c.dynamicSmemBytes = smem, c.stream = s;
    cudaLaunchAttribute at[1];
    if (pc::dep_launch) {  // tune.cuh DepLaunch
        at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[0].val.programmaticStreamSerializationAllowed = 1;
        c.attrs = at, c.numAttrs = 1;
    }
    return pc_hook_launch_ex(&c, (const void*)k, args);
}
