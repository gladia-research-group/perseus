"""The paths and names of earlier versions: every module, function and constant that was public before keeps working.

`MODULES`: a module that moved as a whole, {old: new}; the old path is the new module itself. `NAMES`: {old module: {new
module: the names now there}}, for a module that was split. Code that was rewritten keeps its old names and arguments in
this package's modules, on the new code. Nothing here is imported before an old path is used.

`install` (perseus/__init__.py) serves the modules that are gone; a module that is still there ends with
`__getattr__ = moved(__name__)`. python/tests/test_compat_cpu.py holds the full list of the old names."""
from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
import types

MODULES = {
    "examples.defaults": "defaults",
    "examples.llama.block": "decoder.block",
    "examples.gpt2.block": "transformer.decode_block",
    "examples.gpt2.ref": "transformer.mirror",
    "examples.gpt2.slotcache": "transformer.slotcache",
    "impl.conv": "convnet.maps.gapped",
    "impl.bconv": "convnet.maps.batch",
}
NAMES = {
    "examples.bert.model": {
        "compat.bert": "BertPrefill affine_blocked bert_block pcmm_run",
        "impl.driver.model": "ImplModel",
        "impl.pcmm": "PcmmLinear band_shift",
        "impl.prefill.chunks": "Chunks name_inputs",
        "impl.prefill.evict": "evict_block_masks",
        "settings": "switch switch_on",
        "transformer.linears": "qkv_encode qkv_split",
    },
    "examples.bert.planned": {
        "compat.bert": "BertPlannedPrefill",
        "runner.planned": "EncoderPlannedPrefill",
    },
    "examples.bert.run_bert": {
        "runner.whole_input": "FAST",
    },
    "examples.gpt2.model": {
        "impl.attention.caches": "ComplexKVCache KVCache",
        "impl.attention.step_masks": "attention_step_masks complex_attention_step_masks",
        "impl.config": "Configs",
        "impl.driver.model": "ImplModel",
        "impl.head": "centre_lm cutmax_argmax cutmax_argmax_packed decode_logits decode_z feedback_embed final_ln "
            "lm_head make_ones pack_tiles",
        "impl.norm": "norm_step_masks",
        "settings": "switch switch_on",
        "transformer.decode_block": "transformer_block",
        "transformer.report": "dist_gate dist_report kl",
    },
    "examples.gpt2.prefill": {
        "compat.gpt2": "pcmm_run prefill_block prefill_block_blocked prefill_block_diag",
        "impl.activation": "gelu",
        "impl.norm": "norm_lanes",
        "impl.pcmm": "PcmmLinear band_shift",
        "impl.poly": "im_cleanse",
        "impl.prefill.activation": "gelu_joint gelu_pair",
        "impl.prefill.attention": "prefill_attention",
        "impl.prefill.chunks": "join name_inputs split",
        "impl.prefill.diag_linear": "DiagLinear diag_apply diag_bias",
        "impl.prefill.evict": "evict_block_masks",
        "impl.prefill.lockstep": "Pair lockstep_rt",
        "impl.prefill.norm": "norm_all norm_pair shift_lanes",
        "impl.prefill.token_linear": "dense_linear",
        "transformer.dense": "lin_apply tap_rows",
        "transformer.linears": "_kv_packed _pack_kv qkv_encode qkv_split",
        "transformer.report": "dist_report report",
    },
    "examples.gpt2.run_generate": {
        "impl.driver.planned": "PlannedRun",
        "impl.driver.record": "Recorder",
        "transformer.generate": "GenRecorder GenerateRun feedback_stub plan_overlay",
    },
    "examples.gpt2.run_prefill": {
        "runner.env": "gpu_busy",
    },
    "examples.gpt2.weights": {
        "impl.config": "Configs NormCfg",
        "impl.layout": "Dims rearrange_qkv_biases rearrange_qkv_weights rearrange_wo_weights",
        "impl.linear": "EncodedLinear",
    },
    "examples.resnet.batch": {
        "compat.resnet": "B16 ResNet20Batch lp_shifts per_channel relu_exact",
        "convnet.maps.batch": "BGeom apply_lanes batch_conv_map",
        "convnet.maps.linear": "triples_map",
        "convnet.maps.pairs": "join split",
    },
    "examples.resnet.even_relu": {
        "compat.resnet": "load_lp lp_act lp_reference lp_scales lp_shifts per_channel",
    },
    "examples.resnet.fit_relu": {
        "compat.resnet": "Net",
    },
    "examples.resnet.impl": {
        "compat.resnet_driver": "ResnetPlanned",
        "convnet.driver": "ResnetImpl",
        "impl.driver.model": "ImplModel",
        "impl.prefill.chunks": "name_inputs",
        "runner.planned": "EncoderPlannedPrefill",
    },
    "examples.resnet.model": {
        "compat.resnet": "ResNet20 relu_exact",
        "convnet.maps.gapped": "ConvSpec Geom channel_sum conv2d head_geoms",
    },
    "examples.resnet.mux": {
        "compat.resnet": "ResNet20Mux lp_shifts per_channel relu_exact",
        "convnet.layouts.mux": "SPREAD",
        "convnet.maps.copies": "FoldedMap copy_map spread table_map",
        "convnet.maps.gapped": "GRID",
        "convnet.maps.geometry": "MGeom SkewGeom",
        "convnet.maps.linear": "triples_map",
        "convnet.maps.multiplexed": "conv_map",
    },
    "examples.resnet.run": {
        "compat.resnet": "TFHE_SCALE relu_act tfhe_act",
    },
    "examples.resnet.weights": {
        "compat.resnet": "DEPTH WIDTHS blocks reference",
    },
    "examples.resnet18.impl": {
        "compat.resnet_driver": "Resnet18Impl Resnet18Planned ResnetPlanned",
        "convnet.driver": "ResnetImpl",
        "settings": "switch",
    },
    "examples.resnet18.lowdepth": {
        "compat.resnet18": "Act GROUPS NB Net constants conv density exact_mx exact_relu forward logits pool "
            "site_amax spare_tail",
    },
    "examples.resnet18.model": {
        "compat.resnet18": "GRID ResNet18 lp_act relu_act relu_exact s2d4 stem_s2d",
        "convnet.maps.geometry": "MGeom",
        "convnet.maps.linear": "triples_map",
        "convnet.maps.multiplexed": "conv_map",
        "convnet.maps.pairs": "ComplexMap RealOutMap join split",
        "convnet.maps.stream": "StreamBank",
        "settings": "switch",
    },
    "examples.resnet18.run": {
        "compat.resnet18": "guarded",
    },
    "examples.resnet18.weights": {
        "compat.resnet18": "DEPTH WIDTHS blocks dead_stem maxpool_parts reference",
    },
    "examples.sana.cli": {
        "examples.sana.image": "noises",
        "examples.sana.plans": "REGISTRY all_plans plan_info plans_dir registry",
    },
    "examples.sana.fit": {
        "compat.sana_fit": "fit_inv_sqrt fit_ln",
        "dit.fits": "DEG_STEPS _fit_site_aligned fit_cheb_fn fit_recip fit_recip_cheb smoothstep_cheb",
        "dit.refresh": "series_units",
    },
    "examples.sana.fold": {
        "compat.sana_fold": "FH NF block fold_vals from_blocks group linear_attention norm sub_mask unfold_vals "
            "unscale",
        "dit.hidden": "FOLD FOLD_PAIRS RB fold_out_cols fold_weight rotations",
        "dit.layout": "LANES N NCH",
        "examples.sana.layout": "G",
        "impl.prefill.chunks": "join split",
        "settings": "switch_on",
    },
    "examples.sana.impl": {
        "compat.sana": "Pcmms text_kv",
        "dit.refresh": "room_hint",
        "examples.sana.model": "bos_rows text_lins",
        "impl.prefill.chunks": "split",
        "settings": "switch_on",
    },
    "examples.sana.kernels": {
        "compat.sana": "D_REAL TIGHT VALID col_of_lane depthwise3x3 dw_rotations head_total linear_attention "
            "relu_packed s_sums softmax_masked softmax_pair token_stat",
        "dit.cross_attention": "DX KV_HINT_EARLY Pt XA_KEY_FOLD XW _key_group bcast_rows center_keys "
            "cross_attention window_spread window_total xa_scale xhead_perm",
        "dit.depthwise": "DW_HOIST",
        "dit.in_head": "DH LA_HOIST LA_NUM_SUM _ih_masks num_lhs num_rhs rotate_in_head",
        "dit.layout": "LANES N NCH lane_vec slot_of",
        "dit.linear": "PREDIV_FOLD",
        "dit.linear_attention": "LA_QNORM NUM_HINT RELU_NOMASK SPARSE_BLOCK SPARSE_CH",
        "dit.packed": "lane_total packed_group_map packed_lane_map",
        "dit.refresh": "GUARD room_hint",
        "examples.sana.layout": "G IMG TOK",
        "impl.prefill.chunks": "join split",
        "settings": "switch switch_on",
    },
    "examples.sana.layout": {
        "compat.sana": "TIGHT VALID col_of_lane",
        "dit.layout": "blocks_of lane_vec slot_of",
    },
    "examples.sana.mirror_run": {
        "compat.sana_mirror": "MirrorOps main mirror_rt",
        "impl.ops": "NumpyOps",
    },
    "examples.sana.model": {
        "compat.sana": "PCMM_ROOM REFRESH_ROOM block dense_lin text_keys",
        "impl.prefill.chunks": "join split",
    },
    "examples.sana.nl": {
        "compat.sana": "PolyNL",
        "dit.nonlinear": "GLU_LATE SILU_SINGLE_DEGS SILU_SINGLE_EPS SILU_SINGLE_TOL SILU_XFOLD",
        "dit.refresh": "GUARD Room hint joint_force series_units",
        "impl.config": "NormCfg parse_norm",
        "impl.poly": "eval_chebyshev inv_sqrt_newton_d2",
        "settings": "switch switch_on",
    },
    "examples.sana.planned": {
        "decoder.planned": "_key",
        "impl.pcmm": "deferred_planes session_specs",
        "impl.prefill.planned": "PlannedPrefill",
        "impl.pt_classes": "stage_levels store_spare",
        "runner.device_run": "device_run summary",
        "runner.record_cache": "_env_value record_key",
        "runner.stages": "program_digest record_workers",
        "settings": "switch switch_on",
    },
    "examples.sana.run": {
        "examples.sana.twin": "rot_steps",
    },
    "examples.sana.text": {
        "compat.sana": "KN_unscale caption decode decode_sana to_sana",
        "dit.layout": "LANES",
        "dit.softmax": "sm_fold",
        "dit.text_rows": "encode rot_steps",
        "settings": "switch_on",
    },
    "examples.vit.planned": {
        "compat.vit": "VitPlannedPrefill",
        "runner.planned": "EncoderPlannedPrefill",
        "settings": "switch_on",
    },
    "examples.vit.prefill": {
        "compat.vit": "VitPrefill pcmm_run unscale_blocked vit_block",
        "examples.gpt2.prefill": "Gpt2Prefill",
        "impl.pcmm": "PcmmLinear band_shift",
        "impl.prefill.chunks": "Chunks name_inputs",
        "impl.prefill.evict": "evict_block_masks",
        "settings": "switch switch_on",
        "transformer.blocks": "add_rows",
        "transformer.linears": "qkv_encode qkv_split",
    },
    "examples.vit.refit_norm": {
        "transformer.norm_fit": "_fit_module",
    },
    "examples.vit.weights": {
        "compat.references": "block0_taps unscale",
    },
    "examples.whisper.decoder": {
        "examples.gpt2.model": "Gpt2Model",
    },
    "examples.whisper.encoder": {
        "compat.vit": "VitPrefill pcmm_run unscale_blocked",
        "compat.whisper": "WhisperEncoder",
        "impl.pcmm": "PcmmLinear band_shift",
    },
    "examples.whisper.run_asr": {
        "examples.whisper.handoff": "client_secret cross_cts cross_metas encoder_caches import_cts import_pool",
    },
    "examples.whisper.run_encoder": {
        "examples.whisper.handoff": "XKV_METAS export_caches save_xkv_metas stage_out_metas",
        "settings": "switch",
    },
    "impl.attention": {
        "impl.config": "REF_PREV REF_SELF SoftmaxCfg ref_key",
        "impl.layout": "Dims active_mask complex_vlane_mask hrs_pos0 pair_offsets pair_pack_mask pair_pos pair_tx "
            "qkt_complex_odd_mask qkt_group_mask real_head_half_mask real_head_tok0_mask rearrange_qkv_biases "
            "score_mask stride_mask vlane_mask vpair_mask_complex",
        "impl.linear": "linear linear_multi",
        "impl.poly": "cheb_mask_scales cheb_mask_scales_terms eval_chebyshev eval_chebyshev_masked "
            "goldschmidt_inv_ndf goldschmidt_recip im_cleanse rotsum_neg",
    },
    "impl.driver": {
        "impl.attention.pv_product": "pv_product_name",
        "impl.layout": "Dims",
        "impl.ops": "FheOps",
        "impl.pt_classes": "stage_levels store_spare",
        "impl.rt": "Rt",
        "settings": "switch switch_on",
    },
    "impl.mconv": {
        "convnet.maps.copies": "CopyMap FoldedMap _copy_conv copy_map spread table_map",
        "convnet.maps.geometry": "MGeom SkewGeom _pow2",
        "convnet.maps.linear": "LinearMap _Diag _centered _giant_sum _sum_terms triples_map",
        "convnet.maps.multiplexed": "conv_map",
        "convnet.maps.pairs": "ComplexMap RealOutMap join split",
        "convnet.maps.stream": "StreamBank _LazyRowVecs _LazyVecs",
    },
    "impl.prefill": {
        "impl.attention.reference": "sink_only",
        "impl.layout": "cm_params lanes_mask lanes_periodic stride_mask",
        "impl.linear": "linear_multi",
        "impl.pcmm": "session_specs",
        "impl.poly": "eval_chebyshev eval_chebyshev_masked im_cleanse rotsum rotsum_neg",
        "settings": "switch switch_on",
    },
    "serve.gpt2_decode": {
        "runner.token_decode": "PRESET",
    },
}
PACKAGES = ("examples.llama",)      # packages that are gone and held nothing themselves


def _table(name):
    """{public name: the module it is in} of an old module."""
    return {k: "perseus." + new for new, names in NAMES.get(name.removeprefix("perseus."), {}).items() for k in names.split()}


class _Module(types.ModuleType):
    """An old module: a name set on it (a test's switch) is set where the code now reads it: in the module it moved to, and
    for a module that became a package in every module of it that holds the name."""

    def __setattr__(self, attr, value):
        new = None if isinstance(value, types.ModuleType) else _table(self.__name__).get(attr)
        if new is None or new.startswith("perseus.compat."):
            super().__setattr__(attr, value)
            if "__path__" in vars(self) and not isinstance(value, types.ModuleType):
                for name, m in list(sys.modules.items()):
                    if name.startswith(self.__name__ + ".") and attr in vars(m):
                        setattr(m, attr, value)
            return
        old = getattr(importlib.import_module(new), attr)
        for name, m in list(sys.modules.items()):       # the new module, and its package's `from new import attr`
            if name == new or name.startswith(new.rpartition(".")[0] + ".") and vars(m).get(attr, _Module) is old:
                setattr(m, attr, value)


def moved(name):
    """The `__getattr__` of module `name`: its earlier names, looked up where they are now (and set there: _Module)."""
    table = _table(name)
    if name in sys.modules:         # not when it runs as a command
        sys.modules[name].__class__ = _Module

    def __getattr__(attr):
        if attr in table:
            return getattr(importlib.import_module(table[attr]), attr)
        raise AttributeError(f"module {name!r} has no attribute {attr!r}")
    return __getattr__


def earlier_first(old):
    """For a function whose first argument became a description (an Arch, Weights): a call without one goes to the
    function of the same name in this package's module `old`, which takes the earlier arguments."""
    def wrap(new):
        def call(*args, **kw):
            if hasattr(args[0], "__dataclass_fields__") if args else new.__code__.co_varnames[0] in kw:
                return new(*args, **kw)
            return getattr(importlib.import_module(f"{__name__}.{old}"), new.__name__)(*args, **kw)
        for k in ("__name__", "__qualname__", "__module__", "__doc__"):
            setattr(call, k, getattr(new, k))
        return call
    return wrap


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Last on sys.meta_path: asked only for modules that no file provides."""

    def find_spec(self, name, path=None, target=None):
        old = name.removeprefix("perseus.")
        if old == name or old not in MODULES and old not in NAMES and old not in PACKAGES:
            return None
        return importlib.util.spec_from_loader(name, self, is_package=old in PACKAGES)

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        name = module.__name__
        old = name.removeprefix("perseus.")
        if old in MODULES:      # the import system takes what sys.modules holds after this call
            sys.modules[name] = importlib.import_module("perseus." + MODULES[old])
            return
        module.__getattr__, module.__all__ = moved(name), sorted(n for n in _table(name) if n[0] != "_")
        module.__doc__ = "Kept for earlier code; see perseus/compat."

    def get_code(self, name):
        """For `python -m <old module>`."""
        old = name.removeprefix("perseus.")
        new = "perseus." + MODULES[old] if old in MODULES else _table(name).get("main")
        if new is None:
            raise ImportError(f"{name} is not a command", name=name)
        prog = name.rpartition(".")[2] + ".py"              # argparse's; there is no file to name it after
        return compile(f"import sys\nfrom {new} import main\nsys.argv[0] = {prog!r}\nsys.exit(main())", name, "exec")


def install():
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.append(_Finder())
