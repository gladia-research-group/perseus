#!/bin/bash
# ResNet-18 on ImageNet 224 x 224, encrypted, the first 64 images of the fixed validation subset: the number is the
# e2e line (encrypt + server + decrypt, s/image median of all 64; the first image also captures the CUDA graphs);
# SUMMARY gives top-1 and the agreement with the plaintext network of the same activations (agree-with-ref). Expected on
# one RTX PRO 6000: e2e 0.88 s/image, top1=42/64 (original network 43/64), agree-with-ref=64/64, 80.1 GiB on the card; on
# 1000 images (--n 1000) 715/1000 (original network 722/1000: 99.0 % of its accuracy), 1000/1000 agreeing. Two GPUs:
# REMOTE=<index>, the refreshes on the second device (PC_REMOTE_DEVICE), with the plan timed there
# (resnet18_imagenet_2gpu): 0.865 s/image.
#   GPU=0 bash scripts/repro/resnet18.sh
#   GPU=0 REMOTE=1 bash scripts/repro/resnet18.sh
source "$(dirname "$0")/common.sh"
bind $PY -m perseus.examples.resnet18.run --graphs --n 64 "$@"
