> [!NOTE]
> **News.** Llama-3.1-8B decode now defaults to one softmax refresh per layer on a single
> RTX PRO 6000 Blackwell Server Edition with encrypted argmax. In two paired trials the plan took
> **2.971 s per token**, **10.81% less time** than the previous 3.331 s. We timed the last ten
> positions of a 512-token window. A second prompt saved 10.51% in one trial.
>
> Perseus now supports multi-GPU inference! A 128-token Llama-3-8B prefill runs fully encrypted in 26.7 s
> on two GPUs, 1.69× faster than on one ([Two GPUs](#two-gpus)).
>
> Perseus now supports flow matching! Gemma-2-2B and SANA-Sprint 0.6B turn a text prompt into a
> 768 × 768 image fully encrypted, in 259 s on one GPU, with the `perseus-t2i` command
> ([`examples/sana`](python/perseus/examples/sana)).

<p align="center">
  <a href="https://www.uniroma1.it/en"><img src="assets/sapienza-logo.svg" alt="Sapienza University of Rome" height="76"></a>
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.gmu.edu"><img src="assets/GM-monogramRGB-r.png" alt="George Mason University" height="76"></a>
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/paradigma-symbol-white.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/paradigma-symbol.svg">
    <img src="assets/paradigma-symbol.svg" alt="Paradigma" height="76">
  </picture>
</p>

<h1 align="center">Perseus</h1>

<p align="center"><b>A full-stack system for homomorphic model inference</b></p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.04488">📄 <b>Paper</b></a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="https://github.com/gladia-research-group/perseus/tree/speedrun">🏁 <b>Encrypted GPT-2 Speedrun</b></a>
</p>
<p align="center">
  <a href="#results">Results</a> ·
  <a href="#two-gpus">Two GPUs</a> ·
  <a href="#runtime">Runtime</a> ·
  <a href="#reproduce">Reproduce</a> ·
  <a href="#0-install">Install</a> ·
  <a href="#your-own-model">Your own model</a> ·
  <a href="#python-api">Python API</a> ·
  <a href="#citation">Citation</a>
</p>

Perseus runs transformers under fully homomorphic encryption on a single GPU, so the server computes
on data it never sees in the clear. Models, packings, nonlinear approximations and bootstrap
placement are plain Python; each block is compiled into a program that a Rust + CUDA CKKS runtime
replays (its kernels descend from [FIDESlib32bits](https://github.com/gladia-research-group/FIDESlib32bits),
our 32-bit GPU port of [FIDESlib](https://github.com/CAPS-UMU/FIDESlib)).

<p align="center">
  <a href="assets/paper-tables-overview-light.png#gh-light-mode-only"><img src="assets/paper-tables-overview-light.png#gh-light-mode-only" alt="Transformers in Perseus, encrypted, end to end on one and on two RTX PRO 6000 over PCIe and on one NVIDIA B200 with 128-bit security, and the peak GPU memory of each run on one RTX PRO 6000 (Llama-3-8B and Gemma-2-2B stream their weights from host memory, GPT-2 small keeps its weights on the GPU). Llama-3-8B prefill of a 128-token prompt 45.2 s on one GPU, 26.7 s on two (1.69×, 82.6 GiB) and 31.1 s on the B200, decode of one token at a 512-token context 2.97 s on one GPU (48.3 GiB when decoding 16 tokens), 3.07 s on two with the previous plan and 2.40 s on the B200. Gemma-2-2B prefill 29.5 s and 18.1 s (1.63×, 80.5 GiB), decode 5.23 s and 4.42 s per token at a 512-token context (1.18×, 57.1 GiB when decoding 16 tokens). GPT-2 small prefill 5.62 s and 3.58 s (1.57×, 59.5 GiB), 3.86 s on the B200, decode 1.34 s per token at a 512-token context on one GPU (71.0 GiB when decoding 16 tokens) and 1.00 s on the B200. ViT-B/16 15.1 s and 9.59 s per image (1.58×, 59.9 GiB), 10.4 s on the B200. BERT-base 6.86 s and 4.14 s for 128 tokens (1.66×, 58.1 GiB), 4.71 s on the B200. Whisper base.en encoder over one 10-s audio window 18.4 s and 13.4 s (1.38×, 69.9 GiB), 12.7 s on the B200, decode 1.37 s per token of the transcript on one GPU (56.9 GiB) and 0.98 s on the B200. SANA-Sprint 0.6B, with its Gemma-2-2B text encoder, 259 s and 185 s for one 768 × 768 image from a text prompt (1.40×, 76.8 GiB). Llama decode uses the new single-GPU plan. Paired measurements on one RTX PRO 6000 compare each trial with its own baseline. Llama-3.1-8B 128-token prefill from 45.264 to 45.200 s (0.14% lower latency, 1 pair). Llama-3.1-8B decode per token from 3.331 to 2.971 s (10.81% lower latency, 2 pairs). GPT-2 small 128-token prefill from 5.611 to 5.551 s (1.07% lower latency, 2 pairs). GPT-2 small decode per token from 1.354 to 1.251 s (7.65% lower latency, 2 pairs). ViT-B/16 one image from 15.182 to 15.047 s (0.89% lower latency, 2 pairs). BERT-base 128 tokens from 6.865 to 6.793 s (1.05% lower latency, 2 pairs). In a separate 16-token Llama decode with the position cache off, peak memory fell from 48.91 to 48.34 GiB." width="707"></a>
  <a href="assets/paper-tables-overview-dark.png#gh-dark-mode-only"><img src="assets/paper-tables-overview-dark.png#gh-dark-mode-only" alt="Transformers in Perseus, encrypted, end to end on one and on two RTX PRO 6000 over PCIe and on one NVIDIA B200 with 128-bit security, and the peak GPU memory of each run on one RTX PRO 6000 (Llama-3-8B and Gemma-2-2B stream their weights from host memory, GPT-2 small keeps its weights on the GPU). Llama-3-8B prefill of a 128-token prompt 45.2 s on one GPU, 26.7 s on two (1.69×, 82.6 GiB) and 31.1 s on the B200, decode of one token at a 512-token context 2.97 s on one GPU (48.3 GiB when decoding 16 tokens), 3.07 s on two with the previous plan and 2.40 s on the B200. Gemma-2-2B prefill 29.5 s and 18.1 s (1.63×, 80.5 GiB), decode 5.23 s and 4.42 s per token at a 512-token context (1.18×, 57.1 GiB when decoding 16 tokens). GPT-2 small prefill 5.62 s and 3.58 s (1.57×, 59.5 GiB), 3.86 s on the B200, decode 1.34 s per token at a 512-token context on one GPU (71.0 GiB when decoding 16 tokens) and 1.00 s on the B200. ViT-B/16 15.1 s and 9.59 s per image (1.58×, 59.9 GiB), 10.4 s on the B200. BERT-base 6.86 s and 4.14 s for 128 tokens (1.66×, 58.1 GiB), 4.71 s on the B200. Whisper base.en encoder over one 10-s audio window 18.4 s and 13.4 s (1.38×, 69.9 GiB), 12.7 s on the B200, decode 1.37 s per token of the transcript on one GPU (56.9 GiB) and 0.98 s on the B200. SANA-Sprint 0.6B, with its Gemma-2-2B text encoder, 259 s and 185 s for one 768 × 768 image from a text prompt (1.40×, 76.8 GiB). Llama decode uses the new single-GPU plan. Paired measurements on one RTX PRO 6000 compare each trial with its own baseline. Llama-3.1-8B 128-token prefill from 45.264 to 45.200 s (0.14% lower latency, 1 pair). Llama-3.1-8B decode per token from 3.331 to 2.971 s (10.81% lower latency, 2 pairs). GPT-2 small 128-token prefill from 5.611 to 5.551 s (1.07% lower latency, 2 pairs). GPT-2 small decode per token from 1.354 to 1.251 s (7.65% lower latency, 2 pairs). ViT-B/16 one image from 15.182 to 15.047 s (0.89% lower latency, 2 pairs). BERT-base 128 tokens from 6.865 to 6.793 s (1.05% lower latency, 2 pairs). In a separate 16-token Llama decode with the position cache off, peak memory fell from 48.91 to 48.34 GiB." width="707"></a>
</p>

<p align="center">
  <a href="assets/paper-tables-cnn-light.png#gh-light-mode-only"><img src="assets/paper-tables-cnn-light.png#gh-light-mode-only" alt="CNNs in Perseus, encrypted, end to end on one RTX PRO 6000 and on one NVIDIA B200 with 128-bit security, and the peak GPU memory on the RTX PRO 6000. ResNet-18 0.88 s per ImageNet image on one GPU (80.1 GiB), 0.68 s on the B200. ResNet-20 0.163 s for one CIFAR-10 image on one GPU (27.6 GiB), 0.110 s on the B200; 0.038 s per image with 16 images in one run (47.8 GiB), 0.024 s on the B200." width="707"></a>
  <a href="assets/paper-tables-cnn-dark.png#gh-dark-mode-only"><img src="assets/paper-tables-cnn-dark.png#gh-dark-mode-only" alt="CNNs in Perseus, encrypted, end to end on one RTX PRO 6000 and on one NVIDIA B200 with 128-bit security, and the peak GPU memory on the RTX PRO 6000. ResNet-18 0.88 s per ImageNet image on one GPU (80.1 GiB), 0.68 s on the B200. ResNet-20 0.163 s for one CIFAR-10 image on one GPU (27.6 GiB), 0.110 s on the B200; 0.038 s per image with 16 images in one run (47.8 GiB), 0.024 s on the B200." width="707"></a>
</p>

## What's inside

- **Python models, compiled.** GPT-2, Llama-3, BERT, ViT, ResNet-18 on ImageNet, ResNet-20 on CIFAR-10 and
  SANA-Sprint (with its Gemma-2 text encoder) are Python programs on `perseus.impl`
  (`python/perseus/examples/`), with readable packings, nonlinearities and layers. Each block is recorded once
  on a CPU twin, compiled with its plan into a program, and replayed by the runtime with no Python on the
  critical path, from one device arena sized at setup.
- **In-kernel key regeneration.** Half of every key-switching key is regenerated on the GPU from a
  ChaCha12 seed instead of being stored.
- **Complex Cachemir packing.** Two real vectors per ciphertext, in the complex slots of CKKS.
- **Packing- and magnitude-aware bootstrap placement.** GPT-2 runs 416 bootstraps per token,
  against 584–894 for DaCapo, Orion and Fhelipe.
- **CKKS -> TFHE -> CKKS lookup tables.** `perseus.impl.tfhe.tfhe_lut` evaluates a sign or any lookup table on
  chosen slots by programmable bootstrapping (crates `pc-tfhe`, `pc-gpu` `tfhe`), as one planned refresh: exact
  decisions where a polynomial needs high degree (ReLU's sign, argmax, thresholds). A bootstrap takes 1.77 ms
  (40k/s batched) at TFHE-rs's 2-bit failure target (p_fail 2^-139), 3.8× TFHE-rs on the same GPU.
- **Two GPUs.** A prefill splits across two GPUs on one PCIe bus, 1.69× faster for Llama-3-8B.
- **Security.** Every key estimated against the standard lattice attacks and the 2026 ring attacks
  (ePrint 2026/279, 2026/366): all at or above 128 bits; scripts and raw results in [`security/`](security/).

## Results

128-bit security. Prior results on their own hardware, or replicated on ours where the code is released.

<p align="center">
  <a href="assets/paper-tables-llama-light.png#gh-light-mode-only"><img src="assets/paper-tables-llama-light.png#gh-light-mode-only" alt="Encrypted Llama-3-8B. Prefill of a 128-token prompt, seconds. MOAI 3592.0 on H200, NEXUS 829.0 on 4 A100, Euston 484.0, STIP 406.6 (composed timings, amortized over a batch); Odin 366.4 on H100; Cerium 347.5 (replicated on RTX PRO 6000); Sylph 116.0 (composed); Perseus 45.2 on RTX PRO 6000 and 31.1 on B200, open source. Decode of one token, seconds per token at a context size. AR-HE 1569.0 at 32, ROSETTA 311.0 at 512, Cachemir 97.0 at 512, Sylph 31.0 at 128 (all composed timings); Belfort's Bel-0 1.39 at 513 on B200 (from its website); Perseus 2.97 at 512 on RTX PRO 6000 and 2.40 on B200, open source. Paired results on one RTX PRO 6000. Llama-3.1-8B 128-token prefill from 45.264 to 45.200 s (0.14% lower latency, 1 pair). Llama-3.1-8B decode per token from 3.331 to 2.971 s (10.81% lower latency, 2 pairs). In a separate 16-token Llama decode with the position cache off, peak memory fell from 48.91 to 48.34 GiB." width="707"></a>
  <a href="assets/paper-tables-llama-dark.png#gh-dark-mode-only"><img src="assets/paper-tables-llama-dark.png#gh-dark-mode-only" alt="Encrypted Llama-3-8B. Prefill of a 128-token prompt, seconds. MOAI 3592.0 on H200, NEXUS 829.0 on 4 A100, Euston 484.0, STIP 406.6 (composed timings, amortized over a batch); Odin 366.4 on H100; Cerium 347.5 (replicated on RTX PRO 6000); Sylph 116.0 (composed); Perseus 45.2 on RTX PRO 6000 and 31.1 on B200, open source. Decode of one token, seconds per token at a context size. AR-HE 1569.0 at 32, ROSETTA 311.0 at 512, Cachemir 97.0 at 512, Sylph 31.0 at 128 (all composed timings); Belfort's Bel-0 1.39 at 513 on B200 (from its website); Perseus 2.97 at 512 on RTX PRO 6000 and 2.40 on B200, open source. Paired results on one RTX PRO 6000. Llama-3.1-8B 128-token prefill from 45.264 to 45.200 s (0.14% lower latency, 1 pair). Llama-3.1-8B decode per token from 3.331 to 2.971 s (10.81% lower latency, 2 pairs). In a separate 16-token Llama decode with the position cache off, peak memory fell from 48.91 to 48.34 GiB." width="707"></a>
  <br>
  <a href="assets/paper-tables-gemma-light.png#gh-light-mode-only"><img src="assets/paper-tables-gemma-light.png#gh-light-mode-only" alt="Encrypted Gemma-2-2B. Perseus prefill of a 128-token prompt 29.5 s, decode of one token 5.23 s at a 512-token context, on RTX PRO 6000, open source." width="707"></a>
  <a href="assets/paper-tables-gemma-dark.png#gh-dark-mode-only"><img src="assets/paper-tables-gemma-dark.png#gh-dark-mode-only" alt="Encrypted Gemma-2-2B. Perseus prefill of a 128-token prompt 29.5 s, decode of one token 5.23 s at a 512-token context, on RTX PRO 6000, open source." width="707"></a>
  <br>
  <a href="assets/paper-tables-gpt2-light.png#gh-light-mode-only"><img src="assets/paper-tables-gpt2-light.png#gh-light-mode-only" alt="Encrypted GPT-2 small. AR-HE 128-token prefill 18520.0 s, decode 544.0 s per token at context 33. ROSETTA decode 78.6 s at 512 (composed). EncryptedLLM decode 68.0 s at 128. Perseus prefill 5.62 s, decode 1.34 s per token at context 512, on RTX PRO 6000, open source. Experimental results on one RTX PRO 6000. GPT-2 small 128-token prefill from 5.611 to 5.551 s (1.07% lower latency, 2 pairs). GPT-2 small decode per token from 1.354 to 1.251 s (7.65% lower latency, 2 pairs)." width="707"></a>
  <a href="assets/paper-tables-gpt2-dark.png#gh-dark-mode-only"><img src="assets/paper-tables-gpt2-dark.png#gh-dark-mode-only" alt="Encrypted GPT-2 small. AR-HE 128-token prefill 18520.0 s, decode 544.0 s per token at context 33. ROSETTA decode 78.6 s at 512 (composed). EncryptedLLM decode 68.0 s at 128. Perseus prefill 5.62 s, decode 1.34 s per token at context 512, on RTX PRO 6000, open source. Experimental results on one RTX PRO 6000. GPT-2 small 128-token prefill from 5.611 to 5.551 s (1.07% lower latency, 2 pairs). GPT-2 small decode per token from 1.354 to 1.251 s (7.65% lower latency, 2 pairs)." width="707"></a>
  <br>
  <a href="assets/paper-tables-vit-light.png#gh-light-mode-only"><img src="assets/paper-tables-vit-light.png#gh-light-mode-only" alt="Encrypted ViT inference of one image, seconds. FIONA, ViT-S/16, 374.4 on a 48-core CPU (amortized over a batch of 32, retrained polynomial model); ATLAS, ViT-B/16, 2259.0 on RTX 4090; Perseus, ViT-B/16, 15.1 on RTX PRO 6000, open source. Experimental results on one RTX PRO 6000. ViT-B/16 one image from 15.182 to 15.047 s (0.89% lower latency, 2 pairs)." width="707"></a>
  <a href="assets/paper-tables-vit-dark.png#gh-dark-mode-only"><img src="assets/paper-tables-vit-dark.png#gh-dark-mode-only" alt="Encrypted ViT inference of one image, seconds. FIONA, ViT-S/16, 374.4 on a 48-core CPU (amortized over a batch of 32, retrained polynomial model); ATLAS, ViT-B/16, 2259.0 on RTX 4090; Perseus, ViT-B/16, 15.1 on RTX PRO 6000, open source. Experimental results on one RTX PRO 6000. ViT-B/16 one image from 15.182 to 15.047 s (0.89% lower latency, 2 pairs)." width="707"></a>
  <br>
  <a href="assets/paper-tables-bert-light.png#gh-light-mode-only"><img src="assets/paper-tables-bert-light.png#gh-light-mode-only" alt="Encrypted BERT inference of one sentence, seconds per sentence. THOR, BERT-base, 128 tokens, 602.0 on A100; POLARIS, BERT-Mini, 83.0 on A100; Cerium, BERT-base, 128 tokens, 43.6 (replicated on RTX PRO 6000); Perseus, BERT-base, 128 tokens, 6.86 on RTX PRO 6000, open source. Experimental results on one RTX PRO 6000. BERT-base 128 tokens from 6.865 to 6.793 s (1.05% lower latency, 2 pairs)." width="707"></a>
  <a href="assets/paper-tables-bert-dark.png#gh-dark-mode-only"><img src="assets/paper-tables-bert-dark.png#gh-dark-mode-only" alt="Encrypted BERT inference of one sentence, seconds per sentence. THOR, BERT-base, 128 tokens, 602.0 on A100; POLARIS, BERT-Mini, 83.0 on A100; Cerium, BERT-base, 128 tokens, 43.6 (replicated on RTX PRO 6000); Perseus, BERT-base, 128 tokens, 6.86 on RTX PRO 6000, open source. Experimental results on one RTX PRO 6000. BERT-base 128 tokens from 6.865 to 6.793 s (1.05% lower latency, 2 pairs)." width="707"></a>
  <br>
  <a href="assets/paper-tables-resnet-light.png#gh-light-mode-only"><img src="assets/paper-tables-resnet-light.png#gh-light-mode-only" alt="Encrypted ResNet-20 inference of one 32 × 32 CIFAR-10 image, seconds, and top-1 on the CIFAR-10 test set. Orion 618.2 on one CPU thread, open source; Cheddar 0.72 on RTX 5090, 91.95%, library released, ResNet-20 not; Cerium 0.456 on B200 91.4%; Belfort 0.0295, GPU and single image or batch not stated, 92.5% (from its website); Perseus on RTX PRO 6000 0.163 for one image, 92.8% on the first 1,000 test images, and 0.038 per image in a batch of 16, 92.9% on 1,008 (as accurate as its float64 model); on B200 0.110 and 0.024; open source." width="707"></a>
  <a href="assets/paper-tables-resnet-dark.png#gh-dark-mode-only"><img src="assets/paper-tables-resnet-dark.png#gh-dark-mode-only" alt="Encrypted ResNet-20 inference of one 32 × 32 CIFAR-10 image, seconds, and top-1 on the CIFAR-10 test set. Orion 618.2 on one CPU thread, open source; Cheddar 0.72 on RTX 5090, 91.95%, library released, ResNet-20 not; Cerium 0.456 on B200 91.4%; Belfort 0.0295, GPU and single image or batch not stated, 92.5% (from its website); Perseus on RTX PRO 6000 0.163 for one image, 92.8% on the first 1,000 test images, and 0.038 per image in a batch of 16, 92.9% on 1,008 (as accurate as its float64 model); on B200 0.110 and 0.024; open source." width="707"></a>
  <br>
  <a href="assets/paper-tables-whisper-light.png#gh-light-mode-only"><img src="assets/paper-tables-whisper-light.png#gh-light-mode-only" alt="Encrypted Whisper base.en speech to text. Perseus encoder over one 10-s audio window (clips up to 8 s) 18.4 s, decode 1.37 s per token, WER 4.87% on 64 LibriSpeech test-clean clips (its float64 model 4.74%), on RTX PRO 6000, open source." width="707"></a>
  <a href="assets/paper-tables-whisper-dark.png#gh-dark-mode-only"><img src="assets/paper-tables-whisper-dark.png#gh-dark-mode-only" alt="Encrypted Whisper base.en speech to text. Perseus encoder over one 10-s audio window (clips up to 8 s) 18.4 s, decode 1.37 s per token, WER 4.87% on 64 LibriSpeech test-clean clips (its float64 model 4.74%), on RTX PRO 6000, open source." width="707"></a>
  <br>
  <a href="assets/paper-tables-sana-light.png#gh-light-mode-only"><img src="assets/paper-tables-sana-light.png#gh-light-mode-only" alt="Encrypted generation of one image from a text prompt, seconds. Perseus, SANA-Sprint 0.6B with its Gemma-2-2B text encoder, 768 × 768, 2 steps, 259 on RTX PRO 6000, encrypted end to end, open source." width="707"></a>
  <a href="assets/paper-tables-sana-dark.png#gh-dark-mode-only"><img src="assets/paper-tables-sana-dark.png#gh-dark-mode-only" alt="Encrypted generation of one image from a text prompt, seconds. Perseus, SANA-Sprint 0.6B with its Gemma-2-2B text encoder, 768 × 768, 2 steps, 259 on RTX PRO 6000, encrypted end to end, open source." width="707"></a>
</p>

Times exclude key generation, encryption and decryption (the ResNet times include the last two). Llama and Gemma run the base checkpoints, on plain text.

## Two GPUs

With `PC_REMOTE_DEVICE=1` and two visible GPUs (`REMOTE=<index>` for the scripts in `scripts/repro/`), the models
with a two-GPU time in the table at the top split their forward pass across both. The linear layers' weights, the
attention heads, the refreshes and the element-wise work are shared, and the copies between the GPUs overlap with
compute. Each model runs with the two-GPU switches that are fastest for it (`TWO_GPU_ENV` in
`python/perseus/defaults.py`).

Llama-3-8B and Gemma-2-2B also decode on two GPUs, one token at a time as on one. A search places each token's
steps over both GPUs. For Gemma the K cache is split between them, so that each GPU computes the attention scores of its
own half. The first run on a machine searches the placement of each program
class (the positions that share a program) once, which adds about 45 s to that class's first token, and keeps it in
`.cache/placements` (`$PERSEUS_DATA`). The table's times are with the placements kept.

<p align="center">
  <a href="assets/paper-tables-scaling-light.png#gh-light-mode-only"><img src="assets/paper-tables-scaling-light.png#gh-light-mode-only" alt="Scaling with the number of GPUs, seconds on 1, 2, 4 and 8 GPUs and the speedup from one GPU to two. Llama-3-8B prefill of 128 tokens, Cerium on A100 555, 351, 155, 111 (1.58×), on H100 370, 206, 92, 62 (1.80×), on B200 241, 147, 71, 43 (1.64×), Sylph on B200 87, 47, 26 (1.85×) and on RTX PRO 6000 116, 63, 36, 20 (1.84×), composed timings, Perseus on RTX PRO 6000 45.2 and 26.7 (1.69×). BERT-base on 128 tokens, Cerium on A100 66.1, 44.3, 24.6, 19.6 (1.49×), on H100 36.1, 23.9, 13.3, 10.6 (1.51×), on B200 28.3, 19.6, 10.8, 8.8 (1.44×), Perseus on RTX PRO 6000 6.86 and 4.14 (1.66×)." width="707"></a>
  <a href="assets/paper-tables-scaling-dark.png#gh-dark-mode-only"><img src="assets/paper-tables-scaling-dark.png#gh-dark-mode-only" alt="Scaling with the number of GPUs, seconds on 1, 2, 4 and 8 GPUs and the speedup from one GPU to two. Llama-3-8B prefill of 128 tokens, Cerium on A100 555, 351, 155, 111 (1.58×), on H100 370, 206, 92, 62 (1.80×), on B200 241, 147, 71, 43 (1.64×), Sylph on B200 87, 47, 26 (1.85×) and on RTX PRO 6000 116, 63, 36, 20 (1.84×), composed timings, Perseus on RTX PRO 6000 45.2 and 26.7 (1.69×). BERT-base on 128 tokens, Cerium on A100 66.1, 44.3, 24.6, 19.6 (1.49×), on H100 36.1, 23.9, 13.3, 10.6 (1.51×), on B200 28.3, 19.6, 10.8, 8.8 (1.44×), Perseus on RTX PRO 6000 6.86 and 4.14 (1.66×)." width="707"></a>
</p>

```bash
GPU=0 REMOTE=1 bash scripts/repro/llama_prefill128.sh   # Llama-3-8B, 128-token prefill on two GPUs
GPU=0 REMOTE=1 PP=500 bash scripts/repro/gemma2_decode.sh  # Gemma-2-2B, decode at a 512-token context on two GPUs
```

## Runtime

`perseus-core` is the CKKS runtime in `crates/`, written in Rust and CUDA. The table times its
primitives on one RTX PRO 6000, and the two commands under it reproduce the table.

<p align="center">
  <a href="assets/paper-tables-core-light.png#gh-light-mode-only"><img src="assets/paper-tables-core-light.png#gh-light-mode-only" alt="perseus-core CKKS primitives on one RTX PRO 6000, device milliseconds per call for one ciphertext and per ciphertext in a batch of 8. Addition 0.014 and 0.054, multiplication by a scalar 0.017 and 0.037, by a plaintext 0.015 and 0.037, relinearized multiplication 0.356 and 0.415, rescale 0.047 and 0.065, rotation 0.284 and 0.358, forward and inverse NTT 0.057 and 0.089. Bootstraps, dense 12.2 and 12.8, StC first 10.5 and 10.7, sparse 512 slots 10.7 and 11.9, sparse 256 slots 10.0 and 11.4, one slot 5.8 and 6.9. Ring 2^16, 51 + 13 primes in 32-bit words, log QP 1734, dnum 4, 128-bit security." width="707"></a>
  <a href="assets/paper-tables-core-dark.png#gh-dark-mode-only"><img src="assets/paper-tables-core-dark.png#gh-dark-mode-only" alt="perseus-core CKKS primitives on one RTX PRO 6000, device milliseconds per call for one ciphertext and per ciphertext in a batch of 8. Addition 0.014 and 0.054, multiplication by a scalar 0.017 and 0.037, by a plaintext 0.015 and 0.037, relinearized multiplication 0.356 and 0.415, rescale 0.047 and 0.065, rotation 0.284 and 0.358, forward and inverse NTT 0.057 and 0.089. Bootstraps, dense 12.2 and 12.8, StC first 10.5 and 10.7, sparse 512 slots 10.7 and 11.9, sparse 256 slots 10.0 and 11.4, one slot 5.8 and 6.9. Ring 2^16, 51 + 13 primes in 32-bit words, log QP 1734, dnum 4, 128-bit security." width="707"></a>
</p>

```bash
PC_BENCH_CHAIN=n32a4 cargo run --release -p pc-tools -F pc-gpu/mont --bin pc-bench -- modmul --k 1,8 --reps 20   # leaf operations
PC_BENCH_CHAIN=n32a4 cargo run --release -p pc-tools --bin pc-bench -- bts --all --k 1,8 --reps 20 --keys packed  # bootstraps
```

## Reproduce

The single-GPU Llama decode plan matched all 511 reference tokens and encrypted choices on one
teacher-forced window. We timed it with explicit settings. The automatic selection has not been
retimed on GPU. One attention head exceeded 1% mass error in a synthetic stress test.
Use `--legacy-plan` to restore the previous plan. Two-GPU decode and cache handoff keep their existing plans.

The other paired trials are experimental. GPT-2, ViT and BERT each showed higher mean KL in at least one run.

After the [install](#0-install), each script prints one row's time and its accuracy against the
float64 model (`NODE`/`MEMS` bind it to the GPU's NUMA node); each runs the model's default plan
(`python/perseus/defaults.py`).

```bash
GPU=0 NODE=1 MEMS=1,2 bash scripts/repro/llama_prefill128.sh   # Llama-3-8B, 128-token prefill
GPU=0 bash scripts/repro/llama_decode.sh --argmax               # Llama-3.1-8B, full 512-token window
GPU=0 PP=500 bash scripts/repro/llama_decode.sh --argmax        # time the final ten positions after two warm-ups
GPU=0 bash scripts/repro/gpt2_decode_ctx.sh                     # GPT-2, decode up to a 512-token context
GPU=0 bash scripts/repro/gpt2_prefill128.sh                     # GPT-2, 128-token prefill to the first token
GPU=0 bash scripts/repro/bert_base.sh                           # BERT-base, 128 tokens (SST-2)
GPU=0 bash scripts/repro/vit_base.sh                            # ViT-B/16, four EuroSAT images
GPU=0 bash scripts/repro/resnet18.sh                            # ResNet-18, 64 ImageNet images
GPU=0 bash scripts/repro/resnet20.sh                            # ResNet-20, 64 CIFAR-10 images
GPU=0 bash scripts/repro/resnet20.sh --batch 16                 # ResNet-20, 16 images in one encrypted run, four runs
GPU=0 bash scripts/repro/resnet20.sh --sign-relu                # ResNet-20 with the composite-sign ReLU, 64 images
```

`python -m perseus.examples.resnet.fit_relu --name <config>` refits ResNet-20's ReLU on CIFAR-10 training images and
checks that no held-out image leaves its range; `python/perseus/examples/resnet/make_plan_even.sh` cuts the two plans.

Llama-3-8B needs access to `meta-llama/Llama-3.1-8B`; Llama, BERT and ViT were measured on a 96 GB
GPU.

## Layout

- `crates/` the Rust + CUDA runtime
  - `pc-core` the CUDA-free CKKS mathematics (parameters, encoding, keys, bootstrap constants);
    `pc-shadow` the level/degree/scale engine the planner, the recorder and the runtime share;
    `pc-config` the typed run configuration.
  - `pc-cuda`, `pc-kernels`, `pc-cublas`, `pc-gpu` the device runtime (NTT, key switching,
    bootstrap routes, PCMM/CCMM, the plaintext store, one frozen device arena).
  - `pc-program` a recorded block + its plan -> a compiled program, and its replay.
  - `pc-py` the Python extension `perseus._pc`; `pc-client` the CUDA-free client (keys, encryption,
    the wire format); `pc-tools` benchmarks and cross-checks.
- `python/perseus/`
  - `impl/` the Python implementation of encrypted linear layers, attention, normalization and
    activations, the recorder and the planned drivers.
  - `plan/` the planner, which reads a recorded forward pass, simulates how levels are spent,
    places the bootstraps and picks each one's type. It also holds our ports of the DaCapo,
    Orion and Fhelipe planners.
  - `transformer/`, `convnet/`, `dit/`, `runner/` the code the models share: transformer blocks,
    convolutional networks, diffusion transformers, and the planned runs.
  - `decoder/` Llama and Gemma; `examples/{gpt2,bert,vit,whisper,resnet,resnet18,sana}/` the other
    models, with their runners and planning scripts (`make_plan.sh`); `defaults.py` the plan each
    runs by default.
  - `compat/` the import paths of earlier versions.
  - `calibrate/`, `export.py`, `hub.py` the fitting of the polynomial approximations, the export
    of HuggingFace weights, the model download.
  - `client/`, `serve/` the client that holds the secret key and the server that runs on its key bundle.
  - `configs/model/approximation/` the fitted approximations of every model.
- `graphs/` the recorded forward passes the plans are computed from (the Llama ones are not in the
  repository: `graphs/LLAMA.txt` lists them and how to record them).
- `bootstrap_placements/` one directory per plan, each with the recipe that regenerates it and
  the runtime switches it was made for (`PLAN_CMD.txt`).
- `scripts/repro/` one script per result; `scripts/make_plans.sh` replays every plan's recipe;
  `scripts/utils/{dacapo,orion}_upstream/` run the released DaCapo and Orion tools.
- `notebooks/` a custom model on the runtime's operations and the client-server split.
- `tools/` the repo gate (`ci.sh`) and the route-table tool.
- `assets/` the logos and the paper's result tables (`paper-tables.tex`, `results-table.tex`, rendered by
  `render.sh`).

## Your own model

```bash
perseus verify Qwen/Qwen2.5-0.5B       # what Perseus has for a Hugging Face model, and what is missing
perseus run Qwen/Qwen2.5-0.5B          # run it encrypted and print the receipt
perseus implement Qwen/Qwen3-0.6B      # fit, check and plan what is missing (experimental)
```

The receipt gives the bits of the weakest key, the agreement with the plaintext model on fresh inputs, the seconds,
the GPU memory and the command that reproduces it. The commands cover decoders of the Llama kind and BERT; the other
models run from [`scripts/repro/`](scripts/repro/).

When a model needs new code, `implement` hands it to an agent on your own Claude or ChatGPT subscription or API key.
To add a model to Perseus, open a pull request with the
[new-model template](.github/PULL_REQUEST_TEMPLATE/new_model.md).

## Python API

`perseus.impl` is where models are written, as encrypted layers in Python. The recorder runs them
once on a CPU twin (no GPU and no values, only the op stream, the plaintexts and the levels), the
runtime compiles them per block with the plan, and the planned drivers replay them token after token.
`python/perseus/examples/gpt2` is GPT-2 written with it; its runner is the shortest way in.

```bash
source scripts/local_env.sh                     # the weights and the reference outputs (README step 1)
.venv/bin/python -m perseus.examples.gpt2.run_decode --tokens 4 --argmax          # the default plan
.venv/bin/python -m perseus.examples.gpt2.run_decode --fake --tokens 1 --argmax \
    --capture graphs/my_capture                                                  # record for the planner (CPU)
```

The runtime's operations are also callable one at a time, which is how a new model starts
(`notebooks/custom_encrypted_model.ipynb`).

```python
import numpy as np
from perseus import _pc

cfg = _pc.Config.preset("n32_gpt2_decode")             # the 32-bit chain
keys = _pc.KeySource.generate([1, 2, 4, 8], seed=0)     # secret key + the rotations the model uses
sess = _pc.Session(cfg, keys, pool=32, pt_slots=8).complete_setup()
fhe = sess.fhe
x = np.zeros(fhe.slots); x[:16] = np.random.default_rng(0).standard_normal(16)
y = fhe.rotate_and_sum(fhe.square(fhe.encrypt(x, 0)), 1, 16)   # sum of squares into slot 0
print(np.real(fhe.decrypt_slots_complex(y)[0]), np.sum(x ** 2))
sess.close()
```

Branching on encrypted values goes through `perseus.impl.tfhe`: register a table (`register_sign`, `register_lut`)
and the slots it reads (`register_slots`, with the copies a packing replicates), call `tfhe_lut(ops, x, table,
slots)` in a stage, and give the planned session `tfhe=<values per pass>` (`setup_session` registers the tables).
`python -m perseus.examples.resnet.run --plan bootstrap_placements/resnet20_tfhe_argmax --tfhe --tfhe-argmax` runs
ResNet-20 with its ReLU signs and an encrypted argmax head that way.

A new model subclasses `perseus.impl.driver.ImplModel` and lists its stages, the masks each
step needs and its weights; `python/perseus/impl/__init__.py` describes the modules. The client
(`perseus.client`) and the server (`perseus.serve`) split the key holder from the GPU
(`notebooks/client_server.ipynb`).

## Pipeline

The complete sequence for GPT-2 on the 32-bit parameters, from the weights to an encrypted run.
Llama-3 follows the same steps with `python/perseus/decoder/make_plan.sh`. The BERT and ViT
plans ship ready to run. The recordings, the plans and the fitted configs of GPT-2 are already in
the repository, so steps 2 and 3 can be skipped.

### 0. Install

You need the following.
- Linux, an NVIDIA GPU of compute capability 12.0 (Blackwell; the kernels are built for `sm_120`, for a
  B200 set `PERSEUS_CORE_ARCH=100` before the build) and CUDA 13.2 (`CUDA_HOME`, default
  `/usr/local/cuda-13.2`).
- A GPU with enough memory for the run. Decoding peaks at 71.0 GiB with GPT-2 and 48.3 GiB with
  Llama-3-8B, and the Llama-3-8B prefill needs the most, 82.6 GiB (the first table lists every peak,
  measured on a 96 GB GPU).
- The Rust toolchain (`rustup`; `rust-toolchain.toml` pins the version) and Python 3.12.

```bash
git clone https://github.com/gladia-research-group/perseus
cd perseus
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[hf,examples,dev]"
.venv/bin/maturin develop --release              # builds the runtime and installs perseus._pc
```

The weight export and the approximation fitting run without the extension.
`scripts/local_env.sh` sets where the data lives, and a variable you export yourself always wins.

| variable | what it points at | default |
|---|---|---|
| `PERSEUS_DATA` | where the weights, the calibration text and the reference outputs live | `.cache/` |
| `WEIGHTS_PATH` | the exported weights (`weights.bin.zip`) | under `PERSEUS_DATA` |
| `ALL_BLOCKS_IO_DIR` | the reference outputs that encrypted runs are checked against | under `PERSEUS_DATA` |

The CKKS parameters and the runtime switches come from the plan (its `PLAN_CMD.txt`) and the
typed configuration (`perseus._pc.Config`).

### 1. Export the weights, fit the approximations, compute the reference outputs

```bash
.venv/bin/perseus-export --model openai-community/gpt2 --out .cache/models/openai-community/gpt2
mkdir -p .cache/pools
.venv/bin/python -c 'import numpy as np; from omegaconf import OmegaConf; from perseus.calibrate import data; \
    np.save(".cache/pools/openwebtext_gpt2.npy", np.asarray(data.load_token_pool("openai-community/gpt2", \
    OmegaConf.load("python/perseus/configs/dataset/openwebtext.yaml"))))'
.venv/bin/perseus-calibrate model=gpt2 dataset=openwebtext
.venv/bin/python scripts/utils/gen_gpt2_oracle.py --model openai-community/gpt2 \
    --pool .cache/pools/openwebtext_gpt2.npy --out .cache/oracle/gpt2/all_blocks_io
```

The export packs the weights for the runtime. The calibration fits a polynomial approximation
to every nonlinear function (LayerNorm, softmax, GELU and the encrypted argmax) on the value
ranges it sees on OpenWebText. The results use configs fitted the same way for their plans, each
named in its plan's `PLAN_CMD.txt` (`gpt2_base_n32_ctx512s` for the 512-token decode). The last
command runs the plaintext model on a fixed piece of text and saves its inputs and output logits,
the reference outputs that encrypted runs are compared against.

A model fine-tuned for encryption, such as the HEAT GPT-2, is exported on top of its base model
with `--checkpoint` (a `model.pt` file or a HuggingFace repository id).

```bash
.venv/bin/perseus-export --model openai-community/gpt2 \
    --checkpoint gladia/heat-gpt2-small-openwebtext --tag heat --out .cache/models/gladia/heat-gpt2
.venv/bin/python scripts/utils/gen_gpt2_oracle.py --model openai-community/gpt2 \
    --checkpoint gladia/heat-gpt2-small-openwebtext \
    --pool .cache/pools/openwebtext_gpt2.npy --out .cache/oracle/gpt2_heat/all_blocks_io
```

### 2. Record a forward pass

The planner reads a record of one encrypted forward pass, with every encrypted value, how its data
is laid out and the largest magnitude it reaches. The first token runs without a plan on the
CPU twin (the numpy model of the runtime, values included) and is recorded block by block, the
encrypted argmax included.

```bash
source scripts/local_env.sh
.venv/bin/python -m perseus.examples.gpt2.run_decode --fake --tokens 1 --argmax \
    --capture graphs/gpt2_decode
```

A recording belongs to one approximation config and one set of runtime switches, and changing either
means recording again.

### 3. Plan

The planner runs on the CPU, in seconds per plan (the comparison tools take minutes). Each plan
directory's `PLAN_CMD.txt` holds its recipe, and `make_plans.sh` replays them.

```bash
bash scripts/make_plans.sh gpt2_decode                # the GPT-2 decode plan
bash scripts/make_plans.sh                            # every plan whose recording is in the repository
```

`python -m perseus.plan --help` lists the planner's options, among them the safety margin on
recorded magnitudes (`--mag-safety`), the accuracy target (`--err-target`), the largest scaling
setting (`--cf-max`), the sizes of the cheaper bootstrap (`--sparse-slots`), removing bootstraps
that turn out redundant (`--prune`) and the placement algorithm
(`--placer {min_cut,ilp,orion,dacapo,fhelipe}`, where `ilp` is the exact algorithm). The 32-bit
plans estimate each bootstrap's error from measurements (`python/perseus/plan/data/bts_accuracy_n32.json`),
the 64-bit plans from a formula.

The comparison plans of the placement study come from the released
tools. DaCapo needs its compiler, `hecate-opt`, built once (LLVM/MLIR 18); Orion's solver is
downloaded and patched on first use.

```bash
bash scripts/utils/dacapo_upstream/build_hecate.sh
bash scripts/make_plans.sh python/dacapo python/orion python/fhelipe
```

### 4. Run encrypted

```bash
source scripts/local_env.sh
DECODE=".venv/bin/python -m perseus.examples.gpt2.run_decode --tokens 16 --argmax"
$DECODE                                                        # the default plan
CTX=1024 bash scripts/repro/gpt2_decode_ctx.sh                 # up to GPT-2's 1024-token context (its reference: the script)
```

Generation feeds each token back without decrypting it. The encrypted argmax picks the token, its
embedding is computed from the ciphertext, and the next position starts from there
(`run_generate`, which checks the tokens against greedy decoding of the plaintext model).

```bash
.venv/bin/python -m perseus.examples.gpt2.run_generate --prompt 3 --tokens 4
```

The runtime runs planned only. Every block is a program compiled from its recording and its
plan, and a plan that does not bind fails at compile time. The decode runs are teacher-forced
(each position's input is the reference token's embedding); the encrypted argmax runs on every
position. A plan that binds at every cache length (`SM_PERIODIC=2` in its `runtime=` line, the
1024-context plan) records every position at setup and compiles one program per structure class.

A run passes when it prints `[decode] PASS`, which means that at every position the reference token
stays among the top few of the encrypted output, and the divergence from the plaintext output stays
small (a broken run shows a KL above 50). Matching the plaintext top token is reported but not
required. Time a run on an otherwise idle machine, with the process pinned to the GPU's NUMA node
(`numactl --cpunodebind=<node> --membind=<node>`).

## Encrypted GPT-2 Speedrun

A public leaderboard for encrypted GPT-2 small on one GPU, in two tracks, Prefill-128 and Decode-8, at 128-bit
security and a fixed accuracy. It lives on the [`speedrun` branch](https://github.com/gladia-research-group/perseus/tree/speedrun):
the rules, the harness that times entries and the records. Every entry is a pull request against that branch.

## Citation

If you use Perseus, please cite the paper, [arXiv:2611.04488](https://arxiv.org/abs/2611.04488):

```bibtex
@misc{zirilli2026perseus,
  title         = {Perseus: A Full-Stack System for Homomorphic Model Inference},
  author        = {Zirilli, Alessandro and Marincione, Davide and Kornaropoulos, Evgenios M. and Ateniese, Giuseppe and Rodol{\`a}, Emanuele},
  year          = {2026},
  eprint        = {2611.04488},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CR},
  doi           = {10.48550/arXiv.2611.04488},
  url           = {https://arxiv.org/abs/2611.04488}
}
```

## License

Perseus is released under the [Business Source License 1.1](LICENSE), free for any
non-commercial use (research, academic, evaluation); commercial use requires prior written
permission from the authors. On the Change Date (2030-08-18) the license converts to GPLv2.

<p align="center">
  <a href="https://gladia.di.uniroma1.it">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/gladia-logo-white.svg">
      <source media="(prefers-color-scheme: light)" srcset="assets/gladia-logo.svg">
      <img src="assets/gladia-logo.svg" alt="GLADIA Research Group" height="56">
    </picture>
  </a>
</p>

<p align="center"><sub><i>Perseus slew Medusa without ever looking at her, only at her reflection in a polished
shield. Perseus runs language models the same way, looking only at the ciphertext.</i></sub></p>
