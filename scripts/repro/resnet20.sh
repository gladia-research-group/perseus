#!/bin/bash
# ResNet-20 on CIFAR-10, encrypted, the first 64 test images: the number is s/image median, from an image's packing and
# encryption to its decrypted logits (of all 64 walls; the first image also captures the CUDA graphs). SUMMARY gives
# top-1, the agreement with the plaintext network of the same ReLU (agree-with-ref) and with the original one
# (agree-with-exact). Expected on one RTX PRO 6000, on 1000 images (--n 1000): 0.163 s/image, top1=928/1000 (original
# network 925/1000), agree-with-ref=1000/1000, 27.6 GiB on the card.
#   GPU=0 bash scripts/repro/resnet20.sh
# --batch 16: 16 images in one encrypted run (--n a multiple of 16), the same ReLU, its own plan; the numbers are s/batch
# median, timed the same way, and s/image, a sixteenth of it. Expected on 1008 images: 0.615 s/batch, 0.038 s/image,
# top1=936/1008 (original network 933/1008), agree-with-ref=1008/1008, 47.8 GiB.
#   GPU=0 bash scripts/repro/resnet20.sh --batch 16
# --sign-relu: one image a run with the composite-sign ReLU (plan resnet20_folded, 24 refreshes instead of 9);
# two GPUs (REMOTE=<index>) take this plan too. --batch 16 runs on one GPU only.
source "$(dirname "$0")/common.sh"
bind $PY -m perseus.examples.resnet.run --graphs --n 64 "$@"
