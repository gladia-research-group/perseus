// The column passes ntt_fwd_cols_d<2> and ntt_inv_cols_d<2> (ntt.cuh) taken apart, for ksmid.cu and emu/cols.cpp. F = 31 is the pass
// itself; without a part the rest stays as it is: without CP_LD the words are made up, without CP_ST they go nowhere, without CP_TR
// neither the transpose nor its barrier, without CP_AR no butterflies (the staged twiddles are then read once each, as the stages do),
// without CP_TW the staged twiddles are made up. CB columns a block. Include arith.cuh and ntt.cuh first.
#pragma once
namespace pc {
namespace ntt {
enum : int { CP_LD = 1, CP_ST = 2, CP_TR = 4, CP_AR = 8, CP_TW = 16, CP_ALL = 31 };
// what a column pass reads: the inverse also N^-1 and its companion by prime (or es, ess by row)
inline NttArgs cp_args(void* base, const uint32_t* roff, const int32_t* rprime, const void* fw, const void* fws, const void* iw, const void* iws, const void* ninv, const void* ninvs, const PrimeConst* pr, int nrows) {
    NttArgs f{};
    f.base = base, f.roff = roff, f.rprime = rprime, f.fw = fw, f.fws = fws, f.iw = iw, f.iws = iws, f.ninv = ninv, f.ninvs = ninvs, f.pr = pr, f.nrows = nrows;
    f.lazy = 2, f.snum = f.xnum = 1;
    return f;
}
template <bool INV, int F, int CB>
__global__ void __launch_bounds__(16 * CB) colp(NttArgs T) {
    using W = uint32_t;
    constexpr int L = 2;
    constexpr bool TR = (F & CP_TR) != 0, AR = (F & CP_AR) != 0, TWS = AR || (F & CP_TW) != 0;
    __shared__ W s[TR ? 256 * CB : 1];
    __shared__ uint2 st[TWS ? 256 : 1];
    __shared__ uint2 swn;
    pdl_trigger();
    const int row = blockIdx.y;
    const uint32_t c = threadIdx.x % CB, q = threadIdx.x / CB;
    const int pid = T.rprime[row];
    const W *const w = (const W*)(INV ? T.iw : T.fw) + (size_t)pid * N, *const ws = (const W*)(INV ? T.iws : T.fws) + (size_t)pid * N;
    if constexpr (TWS) {
#pragma unroll
        for (int k = 0; k < 256; k += 16 * CB)
            if (16 * CB <= 256 || threadIdx.x < 256) st[k + threadIdx.x] = (F & CP_TW) ? tw2(w, ws, k + threadIdx.x) : make_uint2(row + 77 * k + threadIdx.x, 991 * (k + threadIdx.x));
    }
    W* const a = (W*)T.base + (size_t)T.roff[row] * N + blockIdx.x * CB + c;
    const W p = (W)T.pr[pid].p, p2 = kp<W>(p, 2), p8 = kp<W>(p, 8);
    W ni = 0, nis = 0;
    if constexpr (INV && AR) {
        ni = T.es ? ((const W*)T.es)[row] : ((const W*)T.ninv)[pid], nis = T.es ? ((const W*)T.ess)[row] : ((const W*)T.ninvs)[pid];
        if (threadIdx.x == 0) swn = fold_scalar(w[1], ni, nis, p, T.pr[pid].mu_lo);
    }
    W x[16], sink = 0;
    pdl_wait();
    // the forward pass takes rows q + 16 j first and 16 q + u after the transpose, the inverse the other way round
    auto at = [&](bool far, int j) { return ((far ? q + 16 * j : 16 * q + j) * 256) << 2; };
#pragma unroll
    for (int j = 0; j < 16; ++j) x[j] = (F & CP_LD) ? *boff(a, at(!INV, j)) : p - threadIdx.x - j * row;
    if constexpr (TWS || TR) __syncthreads();
    auto stage = [&](int m, int h, uint32_t base, int S) {  // one stage of the 16 words in distance h, twiddles from st[base] on
#pragma unroll
        for (int j = 0; j < 16; ++j)
            if ((j & h) == 0) {
                if constexpr (AR) {
                    const uint2 t = st[base + j / (2 * h)];
                    if constexpr (INV) gs_lz<W, L>(x[j], x[j + h], t.x, t.y, p, p2);
                    else ct_lz<W, L>(x[j], x[j + h], t.x, t.y, p, p2, p8, S);
                } else if constexpr (TWS) {
                    if ((j & (h - 1)) == 0) {
                        const uint2 t = st[base + j / (2 * h)];
                        sink += t.x ^ t.y;
                    }
                }
            }
    };
    auto low = [&] {  // m = 1..8 (the inverse: 8..2, its last stage below)
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int sg = INV ? 3 - g : g;
            if (!(INV && AR && sg == 0)) stage(1 << sg, 8 >> sg, 1 << sg, sg + 1);
        }
        if constexpr (INV && AR) {
            const uint2 wn = swn;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const W u = x[j], v = x[j + 8];
                x[j] = mul_shoup<W>(gs_sum<W, L>(u, v, p, p2), ni, nis, p);
                x[j + 8] = mul_shoup<W>(gs_dif<W, L>(u, v, p, p2), wn.x, wn.y, p);
            }
        }
    };
    auto high = [&] {  // m = 16..128
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int sg = INV ? 3 - g : g;
            stage(16 << sg, 8 >> sg, (16 << sg) + (q << sg), sg + 5);
        }
    };
    if constexpr (INV) high();
    else low();
    if constexpr (TR) {
#pragma unroll
        for (int j = 0; j < 16; ++j) s[(INV ? 16 * q + j : q + 16 * j) * CB + c] = x[j];
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 16; ++j) x[j] = s[(INV ? q + 16 * j : 16 * q + j) * CB + c];
    }
    if constexpr (INV) low();
    else high();
    if constexpr (TWS && !AR)
        if (sink == 0x9E3779B9u) x[0] = sink;
    if constexpr ((F & CP_ST) != 0) {
#pragma unroll
        for (int j = 0; j < 16; ++j) *boff(a, at(TR ? INV : !INV, j)) = x[j] + (TR || AR ? 0 : 1);  // a word stored back unchanged would compile to nothing
    } else {
        W v = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) v += x[j];
        if (v == 0x9E3779B9u) *a = v;
    }
}
}  // namespace ntt
}  // namespace pc
