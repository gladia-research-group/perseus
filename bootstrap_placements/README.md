# Bootstrap plans

A plan says where an encrypted model refreshes its values (bootstraps) and how. Every directory
here holds one plan file per model stage, `block_N_placement.json`, and a `PLAN_CMD.txt` with the
recipe that regenerates it: the recorded forward pass it was computed from (`graph=`, under
`graphs/`, same name as the plan), the planner settings (`recipe=`), the runtime switches the plan
was cut for (`runtime=`, applied by `--plan`) and the approximation configs (`configs=`).
`python/tests/test_paper_plans.py` replans every directory below from those lines and checks that the
result is identical to the committed files. The Llama and Gemma-2 recordings are not in the repository (`graphs/LLAMA.txt`
and `graphs/GEMMA2.txt` list them and how to record them).

## Result plans

Each runs with `--plan` alone (a window set with `--plan-windows`), and each but `llama31_8b_decode` is its model's
default plan (`python/perseus/examples/defaults.py`); `scripts/repro/` has one script per result.

| directory | model and task |
|---|---|
| `gpt2_decode` | GPT-2, decode with the encrypted argmax up to 32 cached keys (the server, generation and the 16-token decode); block 0 also has its generation plan, `block_0_feedback_placement.json` (`run_generate`: prompt teacher-forced, then each token fed back). The windows' runtime= line and recipe, on their config without the softmax's key lanes (`gpt2_base_n32_ctx512s_nokl`: one plan binds 0..31, past the lanes' 16 keys), recorded at position 0 and merged over positions 0, 8, 16 and 31 (`scripts/utils/merge_window_mags.py`; the window holds its first position, as each window's does); its dense refreshes run the degree-47 EvalMod series with 2 double angles (`bts.em_table` 47:2, two composite levels shallower: BTS_LEVEL 24), on that recording made again with the series (`graphs/gpt2_decode_em47`, the magnitudes of `graphs/gpt2_decode`) |
| `gpt2_gen_topk`, `_topp`, `_draw` | GPT-2 generation with a TFHE sampler as the selection stage (`GPT2_SAMPLER=bootstrap_placements/gpt2_tfhe_<s>_native`, `run_generate`): blocks 0-12 and block 0's generation plan are `gpt2_decode`'s (links), block 13 is the sampler head, planned at `gpt2_decode`'s block-12 exit on its own recording made with the same EvalMod series (PLAN_CMD.txt `block13=`) |
| `gpt2_decode_ctx512_w16`, `_w128` ... `_w512` | GPT-2, decode with the encrypted argmax past 32 cached keys up to a 512-token context: a plan for the first 16 positions, then one per 128-position window (below) |
| `gpt2_decode_ctx1024` | GPT-2, decode up to a 1,024-token context, the default past 512 (below) |
| `gpt2_prefill128` | GPT-2, 128-token prefill to the first token (the last block on the last position, its final LayerNorm, the LM head and the encrypted argmax), planned by `python/perseus/examples/gpt2/make_plan.sh` (`blocks` stage) on the min-cut placer |
| `bert_sst2_128` | BERT-base, SST-2 classification of a 128-token input (blocked attention, the last block on [CLS] alone) |
| `vit_b16_224` | ViT-B/16, one 224 x 224 image |
| `llama31_8b_decode` | Llama-3.1-8B, decode up to a 512-token context in one plan (below) |
| `llama31_8b_decode_ctx512_w16`, `_w128` ... `_w512` | Llama-3.1-8B, decode up to a 512-token context: a plan for the first 16 positions, then one per 128-position window (below) |
| `llama31_8b_decode_ctx512_w512_kdiag_norm14`, `_argmax` | Llama-3.1-8B, decode up to a 512-token context on one GPU: one plan for every position, `_argmax` with the encrypted argmax (below) |
| `llama31_8b_prefill128` | Llama-3.1-8B, 128-token prefill: one planner run (python/perseus/examples/llama/make_plan.sh, `prefill` stage) on the fake recording made under its runtime= line |
| `llama31_8b_prefill128_wide_half` | the same prefill on `llama31_8b_n32_cheb1e-5_kc256w_half` (wider norm and SiLU ranges, the half-temperature softmax in 19 blocks), the default on one GPU (run_handoff.py keeps `llama31_8b_prefill128`): the same recipe, the raise-drop table with blocks 10, 12, 23 and 30 on their own series; factor 3, not the planner's 2, at the first division's refresh after its first step (`attn_softmax_8`) in blocks 1-4, 6, 7, 10, 13, 17, 18, 21-23, 27 and 30, so that no text can carry it past the sine's peak |
| `gemma2_2b_decode_ctx512_w16`, `_w128` ... `_w512` | Gemma-2-2B, decode up to a 512-token context: Llama's window plans recut for Gemma-2 (python/perseus/examples/llama/window_plans.py, `graphs/GEMMA2.txt`) |
| `gemma2_2b_prefill128` | Gemma-2-2B, 128-token prefill: as `llama31_8b_prefill128`, then the raise-drop pass (its rd= line) |

## Placement study (`python/`)

Encrypted GPT-2 small on the 32-bit parameters, every plan computed from
`graphs/gpt2_decode_baselines`. Fhelipe is planned with `python/perseus/examples/gpt2/make_plan.sh`
(the blocks first, then the encrypted argmax), which also removes bootstraps that turn out redundant
(`PLAN_PRUNE=1`, the default). DaCapo and Orion are planned by their released tools (see below) and
left as the tools output them. *Planned* counts the bootstraps a plan places; *executed* also counts
the 23 per token that the model code performs itself, the same for every system. Perseus' own plan
of that study (393 planned, 416 executed per token) has been replaced by `gpt2_decode`.

| directory | system | planned | executed / token |
|---|---|---|---|
| `python/dacapo` | DaCapo (its compiler, `hecate-opt`), level budget 48 | 595 | 618 |
| `python/orion` | Orion (its released solver), level budget 48, 68 bootstraps added by our repair step | 871 | 894 |
| `python/fhelipe` | Fhelipe (our reimplementation), level budget 48, repaired, redundant bootstraps removed | 561 | 584 |
| `python/dacapo_dense` | DaCapo, full-size bootstraps only, level budget 48 | 609 | 632 |
| `python/orion_dense` | Orion, full-size bootstraps only, level budget 50 (no plan exists at 48) | 816 | 839 |
| `python/fhelipe_dense` | Fhelipe, full-size bootstraps only, level budget 50 with its depth limit at 48 | 754 | 777 |
| `python/ablations/cf_fixed_{7,8,9,10}` | Perseus, 32-bit, one fixed scaling setting (correction factor) for every bootstrap | 390–396 | 413–419 |
| `python/ablations/kappa_{1,...,128}` | Perseus, 32-bit, safety margin κ on recorded magnitudes (the main plan uses κ = 2) | 393 each | 416 |

Some bootstraps only need to refresh a few distinct values, because the data repeats across the
ciphertext; the runtime has a cheaper bootstrap for those, and every plan uses it except the
*full-size bootstraps only* ones. Those run with `SPARSE_AUTO=0 SPARSE_BTS_SLOTS=0`. Each plan
records the runtime settings it was computed for and refuses to run under different ones.

In generation, the next token re-enters block 0 as the output of a bootstrap rather than as a
fresh encryption, so block 0 needs its own plan for those tokens:
`block_0_feedback_placement.json`, block 0 planned again the same way from that starting point
(`make_plan.sh ... feedback`; the DaCapo and Orion scripts rerun the tool's block-0 choices). Every
plan above has one except the ablations and `python/orion_dense`: on full-size bootstraps,
Orion's choices cannot fit block 0's first LayerNorm in the level budget from that starting
point, even after repair, so generation refuses that plan. In a *full-size bootstraps only* plan,
the few bootstraps the model code performs itself (in the encrypted argmax) are also full-size, as
they are in such a run (`PLAN_DELIBERATE_CLAMP0`, set by `make_plan.sh` and by the DaCapo and Orion
scripts).

## DaCapo

`python/dacapo` comes from the released DaCapo compiler
([corelab-src/dacapo](https://github.com/corelab-src/dacapo) at `4616402`), run on every block by
`scripts/utils/dacapo_upstream/`:

```bash
bash scripts/utils/dacapo_upstream/build_hecate.sh      # hecate-opt into .cache/dacapo_upstream (LLVM/MLIR 18, SEAL 4.0)
PLAN_PRUNE=0 bash scripts/utils/dacapo_upstream/plan.sh graphs/gpt2_decode_baselines python/dacapo   # add `dense` for full-size bootstraps only
```

`dacapo_4616402.patch` only adds a `--dacapo-plan` pipeline, which runs DaCapo's own analysis
and placement passes without compiling further, and prints where its planner puts bootstraps.
`translate.py` converts each block into DaCapo's input format; where our planner rescales
without a multiplication, it writes a multiplication by a constant, so that DaCapo sees the same
level structure. `ckks_ml48.json` is DaCapo's default configuration with the bootstrap level
limits set to our parameters (5 multiplications between bootstraps). `sites.py` maps DaCapo's
choices back to our recorded values, and `deploy.py` turns them into a plan: it tracks levels,
adds the bootstrap at each block's end that DaCapo assumes (it plans every block from a fresh
input), repairs anything that would run out of levels, and plans the encrypted argmax the way
`make_plan.sh` does.

## Orion

`python/orion` comes from the released Orion bootstrap solver
([baahl-nyu/orion](https://github.com/baahl-nyu/orion) at `be8a827`), run on each block by
`scripts/utils/orion_upstream/`:

```bash
PLAN_PRUNE=0 bash scripts/utils/orion_upstream/plan.sh graphs/gpt2_decode_baselines python/orion   # add `dense` for full-size bootstraps only
```

The solver works with a budget of 50 levels: it cannot represent a block input that has no
levels left, which is how a block starts at 48. The resulting plan is then deployed at the
budget `ML` (48 unless exported); deployed at 50, some solver seeds put a bootstrap past the
range the runtime's bootstrap handles, and the runtime refuses it. The script downloads the
solver into `.cache/orion_upstream` (or uses `ORION_SRC`) and applies `orion_be8a827.patch`,
which changes only what stops the solver on transformer models: two searches that enumerate every
path through the model and never finish, replaced by exact equivalents (counting paths by
dynamic programming, and finding a region as the nodes that are both descendants and
ancestors), and four crashes (branches that rejoin at the same point, three-way branches,
overlapping regions, which are priced as plain layers, and nodes off the paths the solver
analyses, which it leaves without a level and never bootstraps). `marks.py` gives the solver our
recorded forward pass and records where it places bootstraps, for every block including the
encrypted argmax; `deploy.py` turns those into a plan the same way the DaCapo script does.

The solver iterates over Python sets of node names, so its choices depend on Python's hash seed;
the recipe fixes `PYTHONHASHSEED=0`. Both scripts remove redundant bootstraps unless
`PLAN_PRUNE=0`; the shipped DaCapo and Orion plans are the ones without that removal.

## Long-context decode plans (32-bit)

`gpt2_decode_ctx1024` decodes up to GPT-2's 1,024-token context (the main plan binds up to 32 cached keys). It is
captured at position 0 with step-scoped names and the general softmax period, so one plan binds at every cache
length; past 32 keys the softmax refreshes on a sparse route of Gp x 512 slots that the runtime builds as the cache
grows (1024 from 33 keys, up to 16384 from 513), multi-stage past 1024 slots, which is why its softmax refreshes are
planned to land at 32. The magnitudes are the largest of positions 0, 511 and 1023 (`scripts/utils/merge_mags.py`):
the softmax refresh inputs grow with the cache, and factors sized at position 0 wrap. The configs
(`gpt2_base_n32_ctx1024`) refit the softmax on every query position up to 1,024 keys, without the per-cache-length
refine rescale. The runtime records every position on the CPU twin at setup and compiles one program per structure
class (112 for 1,024 positions: the score period, the K bucket and the routes change with the cache), with the K/V
states in pinned host memory and every route resident. Its runtime has the decode's bootstrap switches that move no
level (the sparse -> dense switch merged into the first rotations, StC-first input stages over 6 special primes,
level relinearization keys in EvalMod, loose refresh pairs, the SparseB w14 series), not the rest of the decode
recipe: on this config `SM_CHEB_GS`, and the hybrid chain `n32sph` even without it, lose precision as the cache grows
(median KL ~0.3 at 1008-1023 keys). 1,024 positions (`CTX=1024 scripts/repro/gpt2_decode_ctx.sh`, RTX PRO 6000, host
on 12 CPUs): top-1 993/1024 against the plaintext model, the encrypted argmax 1024/1024, median KL 7.8e-4, 2.41 s per
token at 120-127 keys, 2.55 at 480-511, 2.67 at 992-1023 (without the switches, the same session: 998/1024, 6.9e-4,
2.43 / 2.57 / 2.70 s); setup 33 min (recording 1,024 positions).

`llama31_8b_decode` decodes up to a 512-token context on `llama31_8b_n32_ctx512` (the softmax fitted on every query
position up to 512 keys), captured at position 1 the same way (its recording is not in the repository, `graphs/LLAMA.txt`); its
runtime adds only switches that move no level (the fused EvalMod conversion, SparseB K = 16, refresh pairs): the
raise-drop search, checked on the position-1 recording, leaves sites without headroom once the softmax routes turn
multi-stage. 511 positions of a 512-token window (`scripts/repro/llama_decode.sh --plan
bootstrap_placements/llama31_8b_decode`, RTX PRO 6000): top-1 488/511, median KL 7.4e-4, 14.93 s per token at 500-511
keys; setup 2.5 h (recording 511 positions).

`gpt2_decode_ctx512_w<B>` and `llama31_8b_decode_ctx512_w<B>` are the default decodes up to a 512-token context (GPT-2
past its main plan's 32 keys): a plan for the first 16 positions (`_w16`, the attention's lanes over the keys'
window), then one per 128-position window, `_w<B>` serving the positions below B (`--plan-windows`), each planned on
the magnitudes of its window's positions only. A model's five plans share one runtime= line on the hybrid chain
`n32sph`, one config (`gpt2_base_n32_ctx512s`, `llama31_8b_n32_ctx512_silus`) and recipe (the dense refreshes capped
at the StC-first entry, the strict envelope, no refresh on the softmax's per-key numerators or its reciprocal
rounds' squares, nor on the attention output from its P.V product on: the probabilities refresh on the sparse route
before it), so one session serves them: 133 refreshes per GPT-2 token (11 of them in the encrypted argmax),
279 per Llama token. GPT-2's windows run the dense refreshes on the degree-47 EvalMod series with 2 double angles
(`bts.em_table` 47:2, as `gpt2_decode`), each on its recording made again with the series (a structure capture at
position 0, the window's magnitudes by name; w128 ... w512 on `gpt2_base_n32_ctx512s_nokl`, whose structure the
shipped key-lane config has past 16 keys): 104 refreshes per token instead of 133 (93 + 11 in the argmax at the
runtime), -2.4 to -3.9 % per token over the windows, KL unchanged. Llama's windows run the same series (their recordings made again under the new runtime= line,
`graphs/LLAMA.txt`): 214 refreshes per Llama token instead of 279, -8.5 to -10.5 % per token (medians: w16 5.53 -> 5.05 s,
w128 5.69 -> 5.09 s, w512 6.66 -> 6.10 s); the median KL of w16 / w128 rises about 10x (to 2e-5 / 4e-6), w512's not. Each block's exit refresh then lands as high as the next block leaves room for (`PLAN_EXIT_RAISE=1`, with the hint veto on `.ln_1`): 213 refreshes per token, -4.8 % per token on one GPU (5.42 -> 5.16 s at 500-508 keys) and -4.5 % on two (4.25 -> 4.06 s, the same allocation), the median KL unchanged (2e-6). The P.V rule (`FORBID_STEPS` `.kred`) is main's own, not ported from the speedrun: it buys
precision for +4.4 % per GPT-2 token and +1.3 % per Llama token. `PP=500` runs either
repro script from a plaintext prefix: positions 0-499 on the CPU (`--plain-prefix`), 500-511 encrypted.

`llama31_8b_decode_ctx512_w512_kdiag_norm14_argmax` is Llama's default on one GPU: one plan for every position, on
`llama31_8b_n32_ctx512_norm14` (the softmax's scores shifted to their row's top, one division), the K cache by diagonals
(`SM_KDIAG=64`), 209 refreshes per token with the encrypted argmax. Two GPUs and the prefill's hand-off run the windows.
