#!/bin/bash
# make_plan.sh — capture and plan ResNet-18 / ImageNet (CPU only) on n32sph with StC-first refreshes (examples/resnet's
# resnet20_folded recipe); the default config is the low-depth one (calibrate.py --lp --orig: one even-46 series per
# ReLU on a shared T_3, the pool's comparisons (15,15), one refresh per ReLU raised short by 3-4 levels):
#   bash python/perseus/examples/resnet18/make_plan.sh [graphs/resnet18_imagenet] [resnet18_imagenet]
# The calibration (examples/resnet18/calibrate.py) writes configs/model/approximation/resnet18_imagenet first. The
# input is encrypted at INPUT_LEVEL (48: the stem conv's output meets the StC-first entry 50, its plaintexts small).
# Level-aware ModRaise (PLAN_RAISE_SEARCH): the max-pool comparisons' ReLU branch lands below the max's other operand,
# so their refreshes raise one level short of the top (the drop-1 variants, FIDESLIB_BTS_RAISE_DROPS=1) and land at 30;
# FIDESLIB_CTS_ALT_BUDGET=5 runs those on a 5-stage CtS at the full raise (same landing, cheaper stages).
# PC_MULT_SUM=1 (runtime): the convs' plaintext products summed in one kernel per output.
# PC_PULL_RR=4 (runtime): the ReLUs' and the pool's fused relinearization-rescales pulled into K-batches of four across
# the activation's ciphertexts (the same words).
# NTT_GB (default 34, runtime PC_COEFF_NTT_GB): device GB of stored NTT rows of the streamed convs (packed, the float
# rows they free reused), sized for a 96 GB card: the run stops when it leaves under 5 GB free after the capture; a
# smaller GPU takes a smaller value (0: none).
# CAPTURE_ARGS: run.py switches of the capture (default --fold --drop-dead --pool-late --head-copies: the
# plan carries them, the run reads them).
# RAISE_DROPS: the drops the runtime builds variants for (a site's drop rounds down to one of them; default 1,2,3,4);
# RAISE_DROP_MAX the largest the search may assign (default 4: landing 36, the deepest the StC-first routes allow;
# the composite-ladder configs (resnet18_imagenet_fp) were planned with RAISE_DROPS=1 RAISE_DROP_MAX=3).
set -euo pipefail
PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; REPO="$(dirname "$(dirname "$PKG")")"
GRAPH_DIR="${1:-graphs/resnet18_imagenet}"
OUT_NAME="${2:-resnet18_imagenet}"
INPUT_LEVEL="${INPUT_LEVEL:-48}"
CONFIGS="${CONFIGS:-configs/model/approximation/resnet18_imagenet/configs.json}"
cd "$REPO"
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$(dirname "$PKG")${PYTHONPATH:+:$PYTHONPATH}"
_venv="$REPO/.venv/bin/python"
[ -x "$_venv" ] || _venv=python3
PYTHON="${PYTHON:-$_venv}"
RAISE_DROPS="${RAISE_DROPS:-1,2,3,4}"
CAPTURE_ARGS="${CAPTURE_ARGS---fold --drop-dead --pool-late --head-copies}"     # the exact rewrites (run.py); "" for none
RAISE_DROP_MAX="${RAISE_DROP_MAX:-4}"
NTT_GB="${NTT_GB:-34}"
RUNTIME="FIDESLIB_BTS_STC_FIRST=2 FIDESLIB_BTS_STC_FIRST_ROUTES=dense FIDESLIB_BTS_STC_FIRST_CF=13 FIDESLIB_BTS_STC_FIRST_STAGED_ONLY=0 CHAIN_PRESET=n32sph FAKECAP_STC_ENTRY=50 FIDESLIB_BTS_RAISE_DROPS=$RAISE_DROPS"
SETS=(); for kv in $RUNTIME; do SETS+=(--set "$kv"); done
if [ -z "${SKIP_CAPTURE:-}" ]; then
    rm -rf "$GRAPH_DIR"
    "$PYTHON" -m perseus.examples.resnet18.run --fake --n 1 --twin-limit 400 --input-level "$INPUT_LEVEL" \
        --configs "$CONFIGS" --capture "$GRAPH_DIR" "${SETS[@]}" ${CAPTURE_ARGS:-}
fi
RECIPE="PLAN_SEED_LEVEL=$INPUT_LEVEL PLAN_SPARSE_SLOTS= BTS_LEVEL=28 MAX_LEVEL=54 PLAN_STC_FIRST_ENTRY=50 PLAN_STC_FIRST_FALLBACK=34:1 PLAN_STC_FIRST_REROUTE=1 PLAN_ACC_CHAIN=n32s PLAN_SLIM_CUBIC=1 PLAN_REFRESH_ENV_CAP=50 PLAN_ENV_EFFECTIVE=1 PLAN_REFRESH_ENV_CAP_STEPS=head:54 FORBID_STEPS=relu PLAN_RAISE_DROP_SET=$RAISE_DROPS PLAN_RAISE_DROP_MAX=$RAISE_DROP_MAX PLAN_RAISE_SEARCH=1 PLAN_RAISE_ROUTES=0 ${EXTRA_RECIPE:-}"
env $RECIPE PYTHON="$PYTHON" bash "$PKG/examples/gpt2/make_plan.sh" "$GRAPH_DIR" "$OUT_NAME"
cat > "bootstrap_placements/$OUT_NAME/PLAN_CMD.txt" <<EOT
graph=$GRAPH_DIR
tool=python/perseus/examples/resnet18/make_plan.sh
capture=python -m perseus.examples.resnet18.run --fake --n 1 --twin-limit 400 --input-level $INPUT_LEVEL --configs $CONFIGS --capture $GRAPH_DIR ${SETS[*]} ${CAPTURE_ARGS:-}
recipe=$RECIPE
runtime=$RUNTIME BTS_MAX_INPUT_LEVEL=54 PC_BTS_MERGE_S2D=1 PC_BTS_STC_PS=6 PC_EM_LEVEL_KEYS=1 PC_EM_FUSE_RESCALE=1 PC_BTS_PAIR=1 PC_BTS_PAIR_LOOSE=1 PC_BTS_PAIR_WINDOW=6144 PC_BTS_PAIR_CF_MAX=15 FIDESLIB_CTS_ALT_BUDGET=5 PC_MULT_SUM=1 PC_PULL_RR=4 PC_COEFF_NTT_GB=$NTT_GB ${EXTRA_RUNTIME:-}
note=PC_COEFF_NTT_GB=$NTT_GB: device GB of stored NTT rows of the streamed convs, sized for a 96 GB card (5 GB of it free after the capture, or the run stops); a smaller GPU takes a smaller value (0: none)
configs=$CONFIGS
replanned=dense, one stage, on n32sph (StC-first entry 50), refreshes raise-dropped (drops $RAISE_DROPS), activations of $CONFIGS, multiplexed convs (convnet/maps/multiplexed.py), complex-packed pairs
EOT
