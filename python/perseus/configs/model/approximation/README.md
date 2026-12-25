# Approximation configs

Encrypted models can only add and multiply, so every nonlinear function (LayerNorm's inverse
square root, softmax, GELU and the encrypted argmax) runs as a polynomial or an iterative
approximation. Each `configs.json` holds those approximations for one model and one parameter
set: for every place the function appears, the input interval, the polynomial degree and the
number of iterations, fitted by `perseus-calibrate` on the value ranges that model actually
reaches, plus a record of how it was produced under `meta`. The runtime reads the file given by
`CONFIGS_PATH` as it is.

## What is here

| directory | model | parameters | notes |
|---|---|---|---|
| `gpt2_base_n32` | GPT-2 | 32-bit | GELU as a Chebyshev series; its `cutmax` section drives the encrypted argmax |
| `gpt2_base_n32_ctx512s`, `gpt2_base_n32_pf_cms` | GPT-2 | 32-bit | the default 512-token decode and 128-token prefill, softmax centred on key 0; `cutmax` with slot-mean refreshes, the folded Newton step and one conjugate, `ln_f` folded into the LM head; each LayerNorm's two statistics on one complex ladder (`zladder`). The prefill's softmax takes its active mask into the exp series (`exp_mask_fold`), and its GELU, exp and LayerNorm seed series are refitted by least squares on each block's real inputs at the lowest degree that keeps the error class. The decode's series are refitted the same way, with its masks folded into the exp and GELU series (`exp_mask_fold`, `mask_fold`), the statistics of 14 LayerNorms from one 1-slot refresh (`spru`), the attention's lanes over the first 16 keys (`key_lanes`, `pair_heads`), the scores folded into the Goldschmidt recursion with each round's numerator refreshed before its last squaring and the first round folded too (`gs_num`, `gs_num_refresh`, `gs_num_first`; decode softmax only: the prefill softmaxes' per-lane reciprocals have no gs_num path), and CutMax centred at a usable mask scale (`out_scale`, `lm_centre`, `newton_carry`) |
| `gpt2_base_n32_ctx512s_nokl` | GPT-2 | 32-bit | `gpt2_base_n32_ctx512s` without the softmax's `key_lanes` / `pair_heads` (they act only while one head group fits the key window, under 16 keys): the config of `gpt2_decode`, one plan for 0..31 cached keys |
| `gpt2_base_n32_cm`, `gpt2_base_n32_ctx1024` | GPT-2 | 32-bit | the default decode up to 32 cached keys, and past 512 |
| `llama31_8b_n32_ctx512_silus`, `llama31_8b_n32_cheb1e-5_kc256s` | Llama-3-8B | 32-bit | the default 512-token decode and 128-token prefill, softmax centred on key 0. The prefill's softmax takes its mask into the exp series (`exp_mask_fold`); its SiLU sites run one series each from `single_cheb_coeffs`, refitted with the norm seeds as for GPT-2. The decode's SiLU, exp and RMSNorm seed series are refitted the same way, with its masks folded into the exp and SiLU series (`exp_mask_fold`, `mask_fold`), the attention's lanes over the first 16 keys (`key_lanes`) and gs_num as GPT-2's (`gs_num`, `gs_num_refresh`, `gs_num_first`) |
| `llama31_8b_n32_cheb1e-5_kc256w_half` | Llama-3-8B | 32-bit | `llama31_8b_n32_cheb1e-5_kc256s` with the norm and SiLU series refitted on wider ranges at the same multiplicative depth, where ordinary texts leave them, and `half_first` 2 in 19 layers' softmax: both divisions on numbers of the row alone (`llama31_8b_prefill128_wide_half`) |
| `gemma2_2b_n32`, `gemma2_2b_n32_ctx512`, `gemma2_2b_n32_kc128` | Gemma-2-2B | 32-bit | the base fit (`decoder/calibrate.py`), the default 512-token decode and 128-token prefill (`decoder/tune.py`); the soft-caps as Chebyshev series |
| `gemma2_2b_it_t2i` | Gemma-2-2B-IT (SANA-Sprint's text encoder) | 32-bit | the encoder's 26 layers on the prompt positions after the 207-token public instruction prefix (`calibrate.py --first 207`), each GELU site one series (`single_cheb_coeffs`) |
| `gpt2_base` | GPT-2 | 64-bit | the same fit, GELU as a plain polynomial |
| `gpt2_heat`, `gpt2_heat_n32` | GPT-2 fine-tuned for encryption with HEAT | both | |
| `gpt2_squeeze` | GPT-2 | 64-bit | fewer iterations per function |
| `vit_base`, `vit_base_n32` | ViT-B/16 | both | `vit_base_224` is plan `vit_b16_224`'s (each LayerNorm's two statistics on one complex ladder, `zladder`; `exp_mask_fold` and the refitted series as GPT-2's prefill), `vit_base_224_n` has the two-division softmax with a per-head shift in blocks 1 to 10 and is the default, `vit_base_112` is for 112-pixel images |
| `vit_heat`, `vit_squeeze` | ViT-B/16 | 64-bit | as for GPT-2 |
| `bert_base`, `bert_base_n32` | BERT-base | both | fitted on SST-2; `bert_base_n32_t128` is the default plan's (`zladder`, `exp_mask_fold` and the refitted series as ViT) |
| `bert_heat`, `bert_squeeze` | BERT-base | 64-bit | as for GPT-2 |
| `sana_sprint_t2i` | SANA-Sprint 0.6B (text-to-image; its text encoder's layers in `gemma2_2b_it_t2i`) | 32-bit | fitted by `examples/sana/fit.py` (its arguments under `meta`) on 64 prompts' ranges from `examples/sana/stats.py`, not `perseus-calibrate`: the ReLUs as one-sided composite signs with a polished last stage, the SiLUs as single odd series on unit inputs, the cross-attention scores centred; `pcmm_calib.json` beside it holds the PCMM linears' output bands (`examples/sana/run.py --text --fake --pcmm-calib`) |
| `paper/` | GPT-2, ViT | 64-bit | the exact configs behind the published numbers, kept so those results stay reproducible |

`recount_report.json`, where present, records how a config's iteration counts were derived.

## A config, its recording and its plan belong together

The same name appears in three places: the config here, the recorded forward pass (under
`graphs/`, or `.cache/graph_*`) and the plan (under `bootstrap_placements/`). The three must
always belong to the same model and config.

This matters because a mismatch goes unnoticed: a plan computed from one config's recording,
run with another config, gives a wrong answer rather than an error. Matching names are what
make a wrong pairing visible.

For the same reason the shipped plans are tied to these files. Change a value and the forward
pass must be recorded and planned again (README, steps 2 and 3).
`scripts/utils/lint_approx_config.py` checks a config before recording.
