#!/bin/bash
# Llama-3.1-8B, encrypted decode up to a 512-token context (weights streamed from pinned host memory), teacher-forced on
# the first 512-token OpenWebText window: 511 positions after the BOS prefix, the default plan (one GPU) or window plans
# (python/perseus/defaults.py); the number is the e2e of the positions near 512. TOKENS=16: the short-context
# decode. PP=<n>: positions 0..n-1 computed in plaintext (the exact fp32 model, --plain-prefix), the encrypted decode
# from n.
#   GPU=0 NODE=1 MEMS=1,2 bash scripts/repro/llama_decode.sh
#   GPU=0 PP=500 bash scripts/repro/llama_decode.sh --argmax
# One RTX PRO 6000 Blackwell Server Edition with --argmax uses the single-refresh plan.
# Append --legacy-plan to use the previous placement and cache layout.
# MODEL=<arch.MODELS alias>: another decoder on the same path (scripts/repro/gemma2_decode.sh).
source "$(dirname "$0")/common.sh"
bind $PY -m perseus.decoder.run_decode --tokens "${TOKENS:-511}" --window 0 --window-tokens 512 \
    ${MODEL:+--model "$MODEL"} ${PP:+--plain-prefix "$PP"} --device "$GPU" "$@"
