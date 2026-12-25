// bench/l2write.cu (nvcc -O3 -std=c++17 -gencode arch=compute_100,code=sm_100): what a written byte costs, by the shape of the store. About 15 s. No arguments. Every figure: best of 4.
// A set of M limbs (256 rows of 1 KB each) is swept REPS times by one launch, block tile by block tile, as the transform passes do.
// Each block keeps its place in the limb and moves on by limbs, so all SMs are busy to the end of the launch.
// "store" writes only; "in place" loads the same words with the same shape first (the passes); "copy" loads whole lines from a second set.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <algorithm>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e_ = (x); if (e_) { printf("%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)
constexpr int REPS = 6;
// shapes of one warp instruction: LINE16 32 x 16 bytes in a row (4 lines, all sectors whole; element-wise kernels); LINE4 32 x 4 bytes (1 whole
// line; inverse rows); HALF16 32 x 16 bytes with 16-byte holes, filled by the next instruction (forward rows); COL8 / 16 / 32: column blocks,
// 4 x 32, 2 x 64, 1 x 128 bytes; ROW16 two rows of 16 x 4 bytes (rows as 16 x 16, inverse); BULK 1 KB copies from shared memory, no store port
enum Shape { LINE16, LINE4, HALF16, COL8, COL16, COL32, ROW16, BULK };
enum Mode { STORE, INPLACE, COPY, LOAD };
template <int S> constexpr int THREADS = S == COL32 ? 512 : S == COL8 ? 128 : S == COL16 ? 256 : 128;
template <int S> constexpr int TILES = S == COL32 ? 8 : S == COL16 ? 16 : S == COL8 || S == ROW16 ? 32 : 64;  // blocks a limb
__device__ __forceinline__ void bulk_out(void* dst, const void* src, uint32_t n) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(src);
    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(s), "r"(n) : "memory");
}
template <int S, int MODE>
__global__ void __launch_bounds__(THREADS<S>) sweep(uint32_t* a, const uint32_t* src, int limbs, uint32_t* sink) {
    const uint32_t t = threadIdx.x, lane = t & 31, wp = t >> 5;
    uint32_t v = t + blockIdx.x;
    __shared__ __align__(16) uint32_t buf[S == BULK ? 1024 : 1];
    if (S == BULK) {
        for (int k = 0; k < 8 && S == BULK; ++k) buf[(t + 128 * k) % (S == BULK ? 1024 : 1)] = v + k;
        __syncthreads();
    }
    for (int r = 0; r < REPS; ++r) {
        const size_t l = (size_t)((blockIdx.y + (uint32_t)r * 7u) % (uint32_t)limbs) * 65536;
        if constexpr (S == BULK) {  // a warp sends its row
            uint32_t* const o = a + l + (blockIdx.x * 4 + wp) * 256;
            if (MODE == COPY || MODE == INPLACE) {
                const uint4* p = (const uint4*)((MODE == COPY ? src + (o - a) : o) + 4 * lane);
                const uint4 x = p[0], y = p[32];
                v += x.x ^ x.w ^ y.x ^ y.w;
            }
            if (lane == 0) {
                bulk_out(o, buf + 256 * wp, 1024);
                asm volatile("cp.async.bulk.commit_group;" ::: "memory");
                asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");  // one more may be under way
            }
            __syncwarp();
        } else if constexpr (S == LINE16 || S == HALF16) {
            uint32_t* const o = a + l + (blockIdx.x * 4 + wp) * 256;
            uint4* const o0 = (uint4*)(o + (S == LINE16 ? 4 : 8) * lane);
            const int step = S == LINE16 ? 32 : 1;
            uint4 x = make_uint4(v, v + 1, v + 2, v + 3), y = make_uint4(v + 4, v + 5, v + 6, v + 7);
            if (MODE == COPY) {
                const uint4* p = (const uint4*)(src + (o - a) + 4 * lane);
                x = p[0], y = p[32];
            } else if (MODE != STORE) {
                x = o0[0], y = o0[step];
            }
            if (MODE == LOAD) v += x.x ^ x.y ^ x.z ^ x.w ^ y.x ^ y.y ^ y.z ^ y.w;
            else ++x.x, ++y.x, o0[0] = x, o0[step] = y;
        } else {
            constexpr int CB = S == COL32 ? 32 : S == COL8 ? 8 : 16;
            constexpr int K = S == LINE4 ? 8 : 16;
            uint32_t *o, st;
            if (S == LINE4) o = a + l + (blockIdx.x * 4 + wp) * 256 + lane, st = 32;
            else if (S == ROW16) o = a + l + (blockIdx.x * 8 + (t >> 4)) * 256 + (t & 15), st = 16;
            else o = a + l + (t / CB) * 16 * 256 + blockIdx.x * CB + t % CB, st = 256;
            uint32_t x[K];
#pragma unroll
            for (int k = 0; k < K; ++k) x[k] = MODE == STORE ? v + k : MODE == COPY ? src[(o - a) + k * st] : o[k * st];
#pragma unroll
            for (int k = 0; k < K; ++k) {
                if (MODE == LOAD) v += x[k];
                else o[k * st] = x[k] + 1;
            }
        }
    }
    if (S == BULK && lane == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    if (v == 0x12345678u) sink[0] = v;
}
static cudaStream_t st;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static uint32_t *A, *B, *sink;
template <int S, int MODE>
static void one(int limbs) {
    double best = 1e9;
    for (int b = 0; b < 4; ++b) {
        CK(cudaStreamSynchronize(st));
        const double t = now();
        for (int i = 0; i < 4; ++i) sweep<S, MODE><<<dim3(TILES<S>, limbs), THREADS<S>, 0, st>>>(A, B, limbs, sink);
        CK(cudaStreamSynchronize(st));
        best = std::min(best, (now() - t) / 4);
    }
    printf(" %7.2f", (double)limbs * 262144 * REPS / best / 1e12), fflush(stdout);
}
template <int S>
static void shape(const char* nm) {
    for (int m = 0; m < 4; ++m) {
        if (S == BULK && m == LOAD) continue;
        printf("%-34s %-9s", nm, m == STORE ? "store" : m == INPLACE ? "in place" : m == COPY ? "copy" : "load");
        for (int limbs : {32, 64, 128, 192, 256, 384, 1024}) {
            if (m == STORE) one<S, STORE>(limbs);
            if (m == INPLACE) one<S, INPLACE>(limbs);
            if (m == COPY) one<S, COPY>(limbs);
            if (m == LOAD) one<S, LOAD>(limbs);
        }
        printf("\n");
    }
}
int main() {
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0)); CK(cudaStreamCreate(&st));
    printf("%s, %d SMs, L2 %d MB. TB/s of the set, one direction (a copy or in-place figure moves as much again the other way)\n", p.name, p.multiProcessorCount, p.l2CacheSize >> 20);
    const size_t bytes = (size_t)1024 * 262144;
    CK(cudaMalloc(&A, bytes)); CK(cudaMalloc(&B, bytes)); CK(cudaMalloc(&sink, 64)); CK(cudaMemsetAsync(A, 1, bytes, st)); CK(cudaMemsetAsync(B, 1, bytes, st));
    printf("%-34s %-9s", "a warp instruction / set, MB", ""); for (int l : {32, 64, 128, 192, 256, 384, 1024}) printf(" %7d", l / 4); printf("\n");
    shape<LINE16>("4 whole lines (element-wise)"); shape<LINE4>("1 whole line (inverse rows)"); shape<HALF16>("16 of every 32 bytes (fwd rows)");
    shape<COL8>("4 x 32 bytes (8 columns)"); shape<COL16>("2 x 64 bytes (16 columns)"); shape<COL32>("1 x 128 bytes (32 columns)"); shape<BULK>("1 KB bulk copies");
}
