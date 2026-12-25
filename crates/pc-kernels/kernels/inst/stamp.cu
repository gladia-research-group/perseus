// PC_TL (diagnostic): a one-thread kernel writing the device's %globaltimer (ns) into buf[idx] (mapped pinned host
// memory, portable: every device writes it directly); capturable like any launch, so it times steps inside graphs.
#include <cuda_runtime.h>
#include <stdint.h>

__global__ void pc_stamp_k(unsigned long long* buf, int idx) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    buf[idx] = t;
}

extern "C" int pc_stamp(unsigned long long* buf, int idx, void* stream) {
    pc_stamp_k<<<1, 1, 0, (cudaStream_t)stream>>>(buf, idx);
    return (int)cudaGetLastError();
}

extern "C" unsigned long long* pc_stamp_alloc(size_t n) {
    void* p = nullptr;
    if (cudaHostAlloc(&p, n * sizeof(unsigned long long), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        return nullptr;
    }
    return (unsigned long long*)p;
}

// PC_FORK_SOLID: an empty plain launch. It starts when every grid before it on the stream is complete, whatever those let
// start early, and lets nothing start early itself: an event recorded behind it stands for finished work.
__global__ void pc_solid_k() {}
extern "C" int pc_solid(void* stream) {
    pc_solid_k<<<1, 1, 0, (cudaStream_t)stream>>>();
    return (int)cudaGetLastError();
}

// PC_FORK_DELAY: one thread that holds its stream for `us` microseconds (a test: a join that is honoured does not notice).
__global__ void pc_spin_k(unsigned us) {
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    while (t - t0 < 1000ull * us);
}
extern "C" int pc_spin(unsigned us, void* stream) {
    pc_spin_k<<<1, 1, 0, (cudaStream_t)stream>>>(us);
    return (int)cudaGetLastError();
}
