#!/bin/bash
# ResNet-18 on ImageNet 224 x 224, encrypted, the first 64 images of the fixed validation subset: the number is the
# e2e line (encrypt + server + decrypt, s/image median of all 64; the first image also captures the CUDA graphs);
# SUMMARY gives top-1 and the agreement with the float64 model. Expected on one RTX PRO 6000: e2e 0.997 s/image,
# top1=42/64 (float64 model 43/64), agree-with-ref=64/64; on 1000 images 714/1000 (float64 model 722/1000), 999/1000
# agreeing. Two GPUs: REMOTE=<index>, the refreshes on the second device (PC_REMOTE_DEVICE).
#   GPU=0 bash scripts/repro/resnet18.sh
#   GPU=0 REMOTE=1 bash scripts/repro/resnet18.sh
source "$(dirname "$0")/common.sh"
bind $PY -m perseus.examples.resnet18.run --graphs --n 64 "$@"
