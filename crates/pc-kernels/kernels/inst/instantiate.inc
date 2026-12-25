// One (word, ModMul) instantiation of every kernel template plus its KernelTable. Included by exactly one TU per
// instantiation after defining PC_W (word type), PC_MM (strategy template) and PC_TABLE (exported function name).
// The kernels live in an anonymous namespace so the TUs' identical W-only templates never collide at link time.
#include <cmath>
#include <cstdlib>
#include <cooperative_groups.h>
#include "../args.cuh"

namespace {
#include "../arith.cuh"
#include "../ntt.cuh"
#include "../bconv.cuh"
#include "../elem.cuh"
#include "../ks.cuh"
#include "../cts.cuh"
#include "../em.cuh"
#include "../rescale.cuh"
#include "../automorph.cuh"
#include "../encode.cuh"
#include "../encrypt.cuh"
#include "../keygen.cuh"
#include "../bts.cuh"
#include "../spru.cuh"
#include "../pcmmfast.cuh"
#include "../tfhe.cuh"
#include "../ccmmfast.cuh"
#include "../coeffrows.cuh"
#include "../coeffmany.cuh"
#include "../kspairs.cuh"
#include "../ntt_conv.cuh"
#include "../ks_mid.cuh"
#include "../fpred.cuh"

using W = PC_W;
using MM = pc::PC_MM<W>;
}  // namespace

extern "C" const KernelTable* PC_TABLE() {
    static constexpr KernelTable T = {
        PC_KERNELS_ABI,
        (uint32_t)sizeof(W),
        MM::KIND,
        (uint32_t)PC_LOGN,
        &pc::ntt::fwd<W>,
        &pc::ntt::inv<W>,
        &pc::bconv::launch<W, MM>,
        &pc::elem::add_l<W>,
        &pc::elem::scale_l<W>,
        &pc::elem::sub_mul_l<W>,
        &pc::elem::copy_l<W>,
        &pc::elem::pt_dot_l<W, MM>,
        &pc::fpred::dot<W, MM>,
        &pc::fpred::regen<W, MM>,
        &pc::ks::expand_l<W, MM>,
        &pc::fpred::stage<W, MM>,
        &pc::fpred::tensor<W, MM>,
        &pc::em::md_epilogue_l<W>,
        &pc::em::wsum_l<W>,
        &pc::em::add_const_l<W>,
        &pc::em::mul_table_l<W, MM>,
        &pc::rescale::coef_l<W, MM>,
        &pc::rescale::combine_l<W>,
        &pc::automorph::launch<W>,
        &pc::encode::launch<W, MM>,
        &pc::encrypt::launch<W, MM>,
        &pc::keygen::gen_l<W, MM>,
        &pc::keygen::unpack_l<W>,
        &pc::bts::mod_raise_l<W, MM>,
        &pc::bts::small_int_l<W, MM>,
        &pc::spru::extract<W>,
        &pc::spru::fft_pass,
        &pc::spru::scatter<W>,
        &pc::fpred::stage_regen<W, MM>,
        &pc::fpred::key<W, MM>,
        &pc::pcmmf::launch_any<W>,
        &pc::ccmmf::launch_any<W>,
        &pc::em::wsum_k_l<W>,
        &pc::em::combine_to_l<W>,
        &pc::em::md_epilogue_to_l<W>,
        &pc::bts::small_int1_l<W, MM>,
        &pc::coeffrows::launch<W, MM>,
        &pc::em::mul_add_l<W, MM>,
        &pc::rescale::fwd_l<W, MM>,
        &pc::em::mul_add_n_l<W, MM>,
        &pc::em::tensor_y_l<W, MM>,
        &pc::em::wsum_multi_l<W>,
        &pc::bconv::launch_wide<W, MM>,
        &pc::tfhe::launch,
        &pc::fpred::tensor_sum<W, MM>,
        &pc::em::tensor_multi_l<W, MM>,
        &pc::em::tensor_seeded_l<W, MM>,
        &pc::elem::many_l<W>,
        &pc::em::submul_many_l<W, MM>,
        &pc::ks::pack_split_l<W>,
        &pc::ks::pack_dot_l<W, MM>,
        &pc::coeffmany::launch<W, MM>,
        &pc::kspairs::launch<W, MM>,
        &pc::convntt::launch<W, MM>,
        &pc::ksmid::launch<W, MM>,
    };
    return &T;
}
