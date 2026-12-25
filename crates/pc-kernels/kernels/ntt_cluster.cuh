// A whole 2^16 transform in one launch: a cluster of CS thread blocks holds one row (PC_TUNE_NTT1 = largest chunk that
// takes this path, 0 = off; u32 words, primes below 2^30). Same tables, stages and words as the two launches of ntt.cuh.
//
// Why: a transform of a few rows is not limited by arithmetic. On sm_100 (token trace) an inverse of 4 rows takes 6.6 us
// and one of 26 rows 16 us, while their products need 1 and 3 us of the card: each of the two launches pays its start
// and drain, the words between them go out to global memory and come back, and a row occupies few SMs. Here
// the CS blocks of a cluster (scheduled together by the hardware) do the first pass on 256 / CS columns or rows each,
// write the words straight into the shared memory of the block that needs them next, meet at one cluster barrier and do the
// second pass. A row spreads over CS blocks; global memory is read once and written once.
//
// A block: CB = 256 / CS columns, then CB rows, 16 CB threads of 16 words. Shared memory: 1 KB CB (the columns) + 1088 CB
// bytes (the rows, 272 words apart: ntt.cuh, ROWS16) + the twiddles, staged before the wait on the predecessor.
#pragma once

namespace pc {
namespace ntt {
__device__ __forceinline__ void cluster_sync() {
#if __CUDA_ARCH__ >= 900
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
#endif
}
// the address in block `rank` of the cluster of what `p` is in this block's shared memory
__device__ __forceinline__ uint32_t cluster_addr(const void* p, uint32_t rank) {
    uint32_t r = 0;
#if __CUDA_ARCH__ >= 900
    asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"((uint32_t)__cvta_generic_to_shared(p)), "r"(rank));
#endif
    return r;
}
__device__ __forceinline__ void cluster_store(uint32_t at, uint32_t v) {
#if __CUDA_ARCH__ >= 900
    asm volatile("st.shared::cluster.u32 [%0], %1;" ::"r"(at), "r"(v) : "memory");
#endif
}

template <int CB>
struct ClusterMem {
    uint32_t a[256 * CB];    // columns: row i of column c at a[slot(i) CB + c]
    uint32_t b[QPAD * CB];   // rows: element e of row r at b[272 r + e] (the transpose: 272 r + e + (e >> 4))
    uint2 st[256];           // the column pass's twiddle pairs
    uint2 rt[16 * CB];       // the first four row stages' pairs of each row
    uint2 wn;                // inverse: (w N^-1, companion) of the last stage (ntt_inv_cols_d)
};
extern __shared__ __align__(16) char cluster_sm[];  // one ClusterMem: 37 KB (CS = 16) or 72 KB (CS = 8), past the static limit
// at CB = 16 a warp holds two 16-row groups: neighbours trade places every other group, so both sides of the column
// transpose touch 32 banks
template <int CB>
__device__ __forceinline__ uint32_t slot(uint32_t i) {
    return CB == 16 ? i ^ ((i >> 4) & 1) : i;
}

template <int L, int TW, int CS>
__global__ void __launch_bounds__(16 * (256 / CS)) ntt_fwd_cluster(NttArgs T) {
    using W = uint32_t;
    constexpr int CB = 256 / CS;
    ClusterMem<CB>& sh = *(ClusterMem<CB>*)cluster_sm;
    pdl_trigger();
    const int row = blockIdx.y;
    const uint32_t rank = blockIdx.x, t = threadIdx.x;
    const uint32_t c = t % CB, g = t / CB, C = rank * CB + c;  // column pass: column, 16-row group
    const uint32_t q = t & 15, r = t >> 4, R = rank * CB + r;  // row pass: 16-element group, row
    const int pid = T.rprime[row];
    const W* const w = (const W*)T.fw + (size_t)pid * N;
    const W* const ws = (const W*)T.fws + (size_t)pid * N;
    if (t < 256) sh.st[t] = tw2(w, ws, t);
    uint2* const rt = sh.rt + 16 * r;
    stage_tw16(rt, w, ws, R, q);
    W* const base = (W*)T.base + (size_t)T.roff[row] * N;
    const W* const in = (T.soff ? (const W*)T.src + (size_t)T.soff[row] * N : base) + C;
    const W p = (W)T.pr[pid].p;
    const W p2 = kp<W>(p, 2);
    const W p4 = L == 2 ? kp<W>(p, 4) : (W)0, p8 = L == 2 ? kp<W>(p, 8) : (W)0;
    W x[16];
    pdl_wait();
#pragma unroll
    for (int j = 0; j < 16; ++j) x[j] = *boff(in, ((g + 16 * j) * 256) << 2);
    for (int m = 1; m < T.snum; ++m) {
#pragma unroll
        for (int j = 0; j < 16; ++j) x[j] = add<W>(x[j], in[m * T.sstride + (g + 16 * j) * 256], p);
    }
    __syncthreads();
#pragma unroll
    for (int s = 0; s < 4; ++s) {  // m = 1..8
        const int h = 8 >> s;
#pragma unroll
        for (int j = 0; j < 16; ++j)
            if ((j & h) == 0) {
                const uint2 z = sh.st[(1 << s) + j / (2 * h)];
                ct_lz<W, L>(x[j], x[j + h], z.x, z.y, p, p2, p8, 1 + s);
            }
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) sh.a[slot<CB>(g + 16 * j) * CB + c] = x[j];
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 16; ++u) x[u] = sh.a[slot<CB>(16 * g + u) * CB + c];
#pragma unroll
    for (int s = 0; s < 4; ++s) {  // m = 16..128
        const int h = 8 >> s, m = 16 << s;
#pragma unroll
        for (int u = 0; u < 16; ++u)
            if ((u & h) == 0) {
                const uint2 z = sh.st[m + (m >> 4) * g + u / (2 * h)];
                ct_lz<W, L>(x[u], x[u + h], z.x, z.y, p, p2, p8, 5 + s);
            }
    }
    {  // rows 16 g .. 16 g + 15 belong to one block of the cluster
        const uint32_t to = cluster_addr(sh.b + QPAD * ((16 * g) % CB) + C, 16 * g / CB);
#pragma unroll
        for (int u = 0; u < 16; ++u) cluster_store(to + 4 * QPAD * u, x[u]);
    }
    cluster_sync();
    W* const tb = sh.b + QPAD * r;
#pragma unroll
    for (int j = 0; j < 16; ++j) x[j] = tb[q + 16 * j];
    __syncwarp();
#pragma unroll
    for (int s = 0; s < 4; ++s) {  // m = 256 << s
        const int h = 8 >> s;
#pragma unroll
        for (int j = 0; j < 16; ++j)
            if ((j & h) == 0) {
                const uint2 z = rt[(1 << s) + j / (2 * h)];
                ct_lz<W, L>(x[j], x[j + h], z.x, z.y, p, p2, p8, 9 + s);
            }
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) tb[q + 17 * j] = x[j];
    __syncwarp();
#pragma unroll
    for (int u = 0; u < 16; ++u) x[u] = tb[17 * q + u];
    ct_stage16<L, 0, (TW > 0)>(x, w, ws, R, q, p, p2, p8);
    ct_stage16<L, 1, (TW > 1)>(x, w, ws, R, q, p, p2, p8);
    ct_stage16<L, 2, (TW > 2)>(x, w, ws, R, q, p, p2, p8);
    ct_stage16<L, 3, (TW > 3)>(x, w, ws, R, q, p, p2, p8);
#pragma unroll
    for (int u = 0; u < 16; ++u) x[u] = canon_sub<L>(x[u], p, p2, p4, p8);
    if (T.epi) {
        const size_t at = (size_t)T.roff[row] * N + R * 256 + 16 * q;
        const W sc = ((const W*)T.es)[pid], scs = ((const W*)T.ess)[pid];
        W* const eo = epi_out<W>(T, row);
#pragma unroll
        for (int u = 0; u < 16; u += 4) epi4<W>(T, eo, at + u, x + u, sc, scs, p);
        return;
    }
    W* const o = base + R * 256 + 16 * q;
#pragma unroll
    for (int u = 0; u < 16; u += 4) store4<W>(o + u, x[u], x[u + 1], x[u + 2], x[u + 3]);
}

template <int L, int TW, int CS>
__global__ void __launch_bounds__(16 * (256 / CS)) ntt_inv_cluster(NttArgs T) {
    using W = uint32_t;
    constexpr int CB = 256 / CS;
    ClusterMem<CB>& sh = *(ClusterMem<CB>*)cluster_sm;
    pdl_trigger();
    const int row = blockIdx.y;
    const uint32_t rank = blockIdx.x, t = threadIdx.x;
    const uint32_t c = t % CB, g = t / CB, C = rank * CB + c;
    const uint32_t q = t & 15, r = t >> 4, R = rank * CB + r;
    const int pid = T.rprime[row];
    const W* const w = (const W*)T.iw + (size_t)pid * N;
    const W* const ws = (const W*)T.iws + (size_t)pid * N;
    if (t < 256) sh.st[t] = tw2(w, ws, t);
    uint2* const rt = sh.rt + 16 * r;
    stage_tw16(rt, w, ws, R, q);
    W* const base = (W*)T.base + (size_t)T.roff[row] * N;
    const W* const in = (T.soff ? (const W*)T.src + (size_t)T.soff[row] * N : base) + R * 256 + 16 * q;
    const W p = (W)T.pr[pid].p;
    const W p2 = kp<W>(p, 2);
    const W ni = T.es ? ((const W*)T.es)[row] : ((const W*)T.ninv)[pid], nis = T.es ? ((const W*)T.ess)[row] : ((const W*)T.ninvs)[pid];
    if (t == 0) sh.wn = fold_scalar(w[1], ni, nis, p, T.pr[pid].mu_lo);
    W x[16];
    pdl_wait();
#pragma unroll
    for (int u = 0; u < 16; u += 4) {
        const V4<W> v = load4_sum<W>(in + u, T.snum, T.sstride, p);
#pragma unroll
        for (int k = 0; k < 4; ++k) x[u + k] = v.v[k];
    }
    gs_stage16<L, 3, (TW > 3)>(x, w, ws, R, q, p, p2);
    gs_stage16<L, 2, (TW > 2)>(x, w, ws, R, q, p, p2);
    gs_stage16<L, 1, (TW > 1)>(x, w, ws, R, q, p, p2);
    gs_stage16<L, 0, (TW > 0)>(x, w, ws, R, q, p, p2);
    W* const tb = sh.b + QPAD * r;
#pragma unroll
    for (int u = 0; u < 16; ++u) tb[17 * q + u] = x[u];
    __syncthreads();  // the transpose, and st / rt / wn
#pragma unroll
    for (int j = 0; j < 16; ++j) x[j] = tb[q + 17 * j];
#pragma unroll
    for (int s = 3; s >= 0; --s) {  // m = 256 << s
        const int h = 8 >> s;
#pragma unroll
        for (int j = 0; j < 16; ++j)
            if ((j & h) == 0) {
                const uint2 z = rt[(1 << s) + j / (2 * h)];
                gs_lz<W, L>(x[j], x[j + h], z.x, z.y, p, p2);
            }
    }
    // element q + 16 j of row R is row R of column q + 16 j
#pragma unroll
    for (int j = 0; j < 16; ++j) cluster_store(cluster_addr(sh.a + slot<CB>(R) * CB + (q + 16 * j) % CB, 16 * j / CB), x[j]);
    cluster_sync();
#pragma unroll
    for (int u = 0; u < 16; ++u) x[u] = sh.a[slot<CB>(16 * g + u) * CB + c];
#pragma unroll
    for (int s = 3; s >= 0; --s) {  // m = 128..16
        const int h = 8 >> s, m = 16 << s;
#pragma unroll
        for (int u = 0; u < 16; ++u)
            if ((u & h) == 0) {
                const uint2 z = sh.st[m + (m >> 4) * g + u / (2 * h)];
                gs_lz<W, L>(x[u], x[u + h], z.x, z.y, p, p2);
            }
    }
    // each thread writes back the 16 slots it read
#pragma unroll
    for (int u = 0; u < 16; ++u) sh.a[slot<CB>(16 * g + u) * CB + c] = x[u];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 16; ++j) x[j] = sh.a[slot<CB>(g + 16 * j) * CB + c];
#pragma unroll
    for (int s = 3; s >= 1; --s) {  // m = 8..2
        const int h = 8 >> s;
#pragma unroll
        for (int j = 0; j < 16; ++j)
            if ((j & h) == 0) {
                const uint2 z = sh.st[(1 << s) + j / (2 * h)];
                gs_lz<W, L>(x[j], x[j + h], z.x, z.y, p, p2);
            }
    }
    const uint2 wn = sh.wn;
#pragma unroll
    for (int j = 0; j < 8; ++j) {  // m = 1 with N^-1 (or the row scalar) folded
        const W u = x[j], v = x[j + 8];
        x[j] = mul_shoup<W>(gs_sum<W, L>(u, v, p, p2), ni, nis, p);
        x[j + 8] = mul_shoup<W>(gs_dif<W, L>(u, v, p, p2), wn.x, wn.y, p);
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) *boff(base + C, ((g + 16 * j) * 256) << 2) = x[j];
}

inline cudaLaunchConfig_t cluster_config(int cs, int m, cudaStream_t s, cudaLaunchAttribute (&at)[2]) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(cs, m);
    cfg.blockDim = dim3(16 * (256 / cs));
    cfg.stream = s;
    cfg.dynamicSmemBytes = cs == 16 ? sizeof(ClusterMem<16>) : sizeof(ClusterMem<32>);
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = cs, at[0].val.clusterDim.y = at[0].val.clusterDim.z = 1;
    at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = 2;
    return cfg;
}
// clusters of cs blocks of kernel k the current device holds at once (0: that size cannot run here)
inline int cluster_room(void (*k)(NttArgs), int cs) {
    cudaLaunchAttribute at[2];
    const cudaLaunchConfig_t cfg = cluster_config(cs, 1, nullptr, at);
    int n = 0;
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)cfg.dynamicSmemBytes) != cudaSuccess ||
        cudaOccupancyMaxActiveClusters(&n, k, &cfg) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return n;
}
template <bool INV, int L, int TW, int CS>
bool cluster_go(const NttArgs& b, int m, cudaStream_t s) {
    void (*const k)(NttArgs) = [] {
        if constexpr (INV) return &ntt_inv_cluster<L, TW, CS>;
        else return &ntt_fwd_cluster<L, TW, CS>;
    }();
    static const int room = cluster_room(k, CS);
    if (room <= 0) return false;
    cudaLaunchAttribute at[2];
    const cudaLaunchConfig_t cfg = cluster_config(CS, m, s, at);
    cudaLaunchKernelEx(&cfg, k, b);
    return true;
}
// the chunk's transform in one launch when the card's choice says so (false: the caller's two launches)
template <int L, bool INV>
bool launch_cluster(const NttArgs& b, int m, cudaStream_t s) {
    if constexpr (L == 0) return false;
    else {
        const Tune& t = tune();
        if (m > t.ntt1) return false;
        const bool full = t.ntt1_tw ? t.ntt1_tw >= 4 : m <= 16;  // few rows: the table's 256 KB more a row cost less than the products
        if (t.ntt1_cs != 8 && (full ? cluster_go<INV, L, 4, 16>(b, m, s) : cluster_go<INV, L, 3, 16>(b, m, s))) return true;
        return full ? cluster_go<INV, L, 4, 8>(b, m, s) : cluster_go<INV, L, 3, 8>(b, m, s);
    }
}
}  // namespace ntt
}  // namespace pc
