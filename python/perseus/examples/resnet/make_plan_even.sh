#!/bin/bash
# make_plan_even.sh — capture and plan the default ResNet-20 (CPU only), one image (mux.py) or 16 images a run (batch.py):
#   bash python/perseus/examples/resnet/make_plan_even.sh [resnet20 | resnet20_batch16]
# The configs.json of that name names the layout and the ReLU (fit_relu.py: x / 2 plus an even degree-30 series per site,
# 5 levels). Two convs and two ReLUs take exactly the 12 levels an EvalMod 23:4 refresh gives, so a residual block takes
# one refresh per ciphertext: 9 a run for one image, 21 (on complex ciphertexts) for 16.
set -euo pipefail
PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; REPO="$(dirname "$(dirname "$PKG")")"
OUT_NAME="${1:-resnet20}"
GRAPH_DIR="${GRAPH_DIR:-graphs/$OUT_NAME}"
CONFIGS="${CONFIGS:-configs/model/approximation/$OUT_NAME/configs.json}"
BATCH=1; [[ "$OUT_NAME" == *batch16* ]] && BATCH=16
cd "$REPO"
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$(dirname "$PKG")${PYTHONPATH:+:$PYTHONPATH}"
_venv="$REPO/.venv/bin/python"
[ -x "$_venv" ] || _venv=python3
PYTHON="${PYTHON:-$_venv}"
RUNTIME="FIDESLIB_BTS_STC_FIRST=2 FIDESLIB_BTS_STC_FIRST_ROUTES=dense FIDESLIB_BTS_STC_FIRST_CF=13 FIDESLIB_BTS_STC_FIRST_STAGED_ONLY=0 CHAIN_PRESET=n32sph FAKECAP_STC_ENTRY=50 PC_BTS_EM_TABLE=23:4"
SETS=(); for kv in $RUNTIME; do SETS+=(--set "$kv"); done
CAPTURE="python -m perseus.examples.resnet.run --fake --n $BATCH --one-stage --twin-limit 400 --configs $CONFIGS --capture $GRAPH_DIR ${SETS[*]}"
rm -rf "$GRAPH_DIR"
"$PYTHON" ${CAPTURE#python }
RECIPE="PLAN_SPARSE_SLOTS= BTS_LEVEL=26 MAX_LEVEL=54 PLAN_STC_FIRST_ENTRY=50 PLAN_STC_FIRST_FALLBACK=32:1 PLAN_STC_FIRST_REROUTE=1 PLAN_ACC_CHAIN=n32s PLAN_SLIM_CUBIC=1 PLAN_REFRESH_ENV_CAP=50 PLAN_ENV_EFFECTIVE=1 PLAN_REFRESH_ENV_CAP_STEPS=head:54 FORBID_STEPS=relu"
env $RECIPE PYTHON="$PYTHON" bash "$PKG/examples/gpt2/make_plan.sh" "$GRAPH_DIR" "$OUT_NAME"
cat > "bootstrap_placements/$OUT_NAME/PLAN_CMD.txt" <<EOF
graph=$GRAPH_DIR
tool=python/perseus/examples/gpt2/make_plan.sh
capture=$CAPTURE
recipe=$RECIPE
runtime=$RUNTIME BTS_MAX_INPUT_LEVEL=54 PC_BTS_MERGE_S2D=1 PC_BTS_STC_PS=6 PC_EM_LEVEL_KEYS=1 PC_EM_FUSE_RESCALE=1 PC_BTS_PAIR=1 PC_BTS_PAIR_LOOSE=1 PC_BTS_PAIR_WINDOW=6144 PC_BTS_PAIR_CF_MAX=15 PC_MULT_SUM=1
configs=$CONFIGS
replanned=dense, one stage, $BATCH image(s) a run, one refresh a residual block and ciphertext (examples/resnet/make_plan_even.sh writes the graph and this plan)
EOF
