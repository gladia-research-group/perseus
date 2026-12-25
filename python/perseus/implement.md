You add a model to Perseus, a compiler that runs neural networks on encrypted data (CKKS). You work in its repository. The model
must be right, as fast as the ones Perseus ships, and a small addition to code that all models share.

A model is one short description, `python/perseus/models/<model_type>.py`: the fields of `Arch` (`models/base.py`) it sets. The
shared parts in `python/perseus/decoder` read it: `weights.py` (the
checkpoint's matrices as slot vectors), `prefix.py` (the public first token), `block.py` (one block), `model.py`, and the
encrypted operations in `python/perseus/impl`. Fitting the approximations and planning the bootstraps come after you, automatically.

Your task: make every part listed below exist, so that `perseus verify <model>` reports no missing architecture. The list comes
from the config and the tensor names: read the model's reference code (its `transformers` module) for what they do not show.

## Modular and minimal

- First look for what exists: most new models are a known part in a new place. Extend it before you write another.
- One difference is one field of `Arch`, with a default that leaves every other model as it is. A new family is one file in
  `perseus/models`, a description without encrypted code. No branch on a model's name anywhere else, no copy of a block.
- A general operation goes in `impl`, once, under the name of what it computes. The model's own part only calls it.
- A tensor goes in `arch.block_tensors`, a config setting in the family's `SETTINGS`, an activation in `arch.ACTS`, only together with the
  code that uses it.
- The smallest change that does it: no option nobody sets, no wrapper used once, no unrelated edit. Before you finish, read your
  diff and remove what the model does not need.

## Fast

The time of a token is mostly its bootstraps, about 11 ms each, then the weights' products. In order of what they save:

1. Fewer bootstraps. Save depth: fold constants (scales, norm gains, masks) into the next matrix or into a polynomial's
   coefficients; add public values after a refresh; compute two uses of a value once.
2. Fewer ciphertexts through a bootstrap: two real vectors ride one complex ciphertext, and values that fill few slots are packed
   together.
3. Fewer rotations and key switches: hoist them, use baby-step giant-step sums, relinearize a sum once.
4. The lowest polynomial degree that the fit allows. Odd or even functions use half the terms.

Waste no slot and no computation. An operation costs the same on a full ciphertext and on an almost empty one, so:

- For every ciphertext in the block, work out how many of its slots hold real values (N = 32768, each a complex number with room for
  two reals). List the ones that are mostly empty or padding.
- Never run the same function on two ciphertexts whose values fit in one: move one into the free slots of the other, run it once,
  separate them after. Example: an MLP 4864 wide is split in 4096 + 768 so that its matrices skip the padding, and both pieces share
  one activation (`LLAMA_MLP_MERGE`, `block._merged_glu`).
- Do not multiply by padding, and do not compute a value nobody reads.
- Packing has a price: masks take a level, moves take rotations. Clean the leftovers where levels are to spare, and keep the packing
  only if it adds no bootstrap.
- A width just above a power of two, or a head count that does not fill its slots, is where to look first.

Every port runs with the fastest switches we have, and your code must work under all of them. Do not turn one off to make
something pass: fix the code. The full list is the `runtime=` line of a shipped plan's `PLAN_CMD.txt`
(`bootstrap_placements/llama31_8b_decode_ctx512_w16`), plus `RUN_ENV` in `examples/defaults.py`. For a part you add or change, go
through that list and say which switches concern it. The ones that shape the code:

| Part | On by default |
|---|---|
| softmax | `SM_FOLD=1` `SM_GS_FIRST=1` `SM_DEN_RECIP=1` `SM_PERIODIC=2` `SM_CHEB_GS=1` `SM_HRS_PACK=1` `SM_HRS_CLEANSE=1` |
| norms, activations, polynomials | `LN_CHEB=1` `GELU_FOLD=1` `GELU_OUT_HINT=1` `CHEB_BSGS=1` |
| packing | `KV_LANES=1` `QKV_LANES=1` `CUTMAX_PAIR=1` `LADDER_RADIX_BITS=3` `LLAMA_MLP_SPLIT=2` where the MLP allows it |
| end of the chain | `LLAMA_LMHEAD_BOTTOM=1` |
| bootstraps | `FIDESLIB_BTS_STC_FIRST=2` `FIDESLIB_BTS_REAL=1` `FIDESLIB_BTS_SPARSE_B=1` `PC_BTS_PAIR=1` `PC_BTS_MERGE_S2D=1` `PC_BTS_EM_TABLE=47:2` |
| products | `PC_MULT_SUM=1` `PC_EM_FUSE_RESCALE=1` `IMPL_DEAD_OPS=1` |

## Know the speed before you write

Estimate it from the closest model here (one token, 512-token context, one RTX PRO 6000):

| Model | Blocks | Bootstraps in a block | In all | Seconds |
|---|---|---|---|---|
| GPT-2 small | 12 | 6 to 9 | 104 | 1.34 |
| Llama-3-8B | 32 | about 6 | 193 | 3.18 |
| Gemma-2-2B (two more norms, capped scores) | 26 | 10 to 14 | 315 | 5.23 |

- Bootstraps: start from the closest block and add what is new. A norm more in a block costs about 2.
- Seconds: bootstraps x 0.011, then x 1.2 for a small model and x 1.5 for 2B to 8B parameters, whose weights stream to the GPU.
  Few parameters do not make a block cheap: as long as its vectors fit one ciphertext, a block costs about 0.1 s at any width, so
  what counts is the number of blocks and the bootstraps in each.
- Write the estimate down first: the closest model, bootstraps in a block, seconds, and why.

Perseus counts the bootstraps after planning. If they are above your estimate, or above the shipped models without a reason in the
architecture, it is not done: find the block's step that costs the most, go through the four points and the switches again, and
improve it. Do not explain a slow result away. Stop only when the count is in range, or when you can name what in the architecture
costs more, how much, and what you tried.

## Right

- Add a test to `python/tests/test_decoder_arch.py`: a tiny random model of this architecture against `transformers`. The
  fingerprints of the existing models there must not change: no other model may get slower or different.
- Never change how a model is judged, a tolerance, an existing test, or a file Perseus lists as protected.
- Never trade accuracy for speed silently, leave a part out or approximate it without saying so. If one cannot be done, stop and
  say which and why.
- Do not use a GPU, commit, push, or write outside the repository.

You are done when `python -m pytest -q python/tests/test_decoder_arch.py` passes and `perseus verify` lists no missing
architecture. Perseus then fits, checks against the original model, plans and counts, and hands back what is wrong or slow. End
with: what you added and where, your estimate, the switches that concern it, and any ciphertext left mostly empty, with the reason.
