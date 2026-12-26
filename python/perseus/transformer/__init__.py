"""The LayerNorm + GELU transformer encrypted on ``perseus.impl`` (GPT-2, BERT, ViT, Whisper), beside perseus.decoder's
RMSNorm / RoPE / gated-MLP one. Every model speaks GPT-2's tensor names; `store.MappedStore` maps other checkpoints'.
- weights, store, slotcache: tensors -> padded, folded, head-ordered matrices -> slot vectors, and their disk cache;
- blocks, linears: one block over a whole input in the channel-blocked layout, pre-norm or post-norm, and its linears;
- whole_input: the forward over a whole input, one stage a block; encoder: the bidirectional model (BERT, ViT,
  Whisper's encoder) and `planned`, its compiled run; dense: GPT-2's prefill without channel blocks;
- decode, decode_block: one token a step over K / V caches (GPT-2, Whisper's decoder); generate: its compiled run with
  the encrypted feedback;
- ref: the exact float64 model; mirror: the approximations' plaintext mirror; report: errors and distributions."""
