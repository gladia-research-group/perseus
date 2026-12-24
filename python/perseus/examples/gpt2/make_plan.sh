#!/bin/bash
# make_plan.sh — plan the bootstraps of a graph captured by the primitives port (CPU only).
# To reproduce a shipped plan use scripts/make_plans.sh <plan> (or python/tests/test_paper_plans.py <plan>): it exports
# the plan's PLAN_CMD.txt recipe= line, runs its stages and its rd= pass. Run bare, this script falls back to the
# built-in recipe below, which no shipped plan uses as is.
#   bash python/perseus/examples/gpt2/make_plan.sh graphs/gpt2_decode gpt2_decode
#   bash python/perseus/examples/gpt2/make_plan.sh graphs/gpt2_decode gpt2_decode argmax
#   bash python/perseus/examples/gpt2/make_plan.sh graphs/gpt2_decode gpt2_decode feedback
# Recipe: the n32 recipe of scripts/make_plans.sh (a planted refresh lands at 36 on the
# composite chain, the block input / a KV-cache read arrive at 34 + a pending rescale = 36,
# MAX_LEVEL=50, kappa=2, CF window up to 20, the measured n32 accuracy table, sparse routes
# {512, 1} with their landings). PLAN_* knobs pass through the env (PLAN_SPARSE_SLOTS= for dense).
#
# The CutMax stage (block n_layers+1) is planned in a SECOND pass, `make_plan.sh <graph> <name>
# argmax`, after the blocks: from the same eager capture, with its entry (level, degree) taken
# from the tail plan's exit instead of the capture (what enters CutMax is what the PLANNED tail
# produces; from the capture's own levels the plan fails the strict level check at its first
# op), and with the hints dissolved, which makes the refresh envelope hard: planned live, its
# hints fire at the top of the chain, where a bootstrap returns garbage silently; dissolved,
# the cut places the refreshes on the same sites with per-site factors and sparse routes.
#
# The feedback stage (generation) plans block 0 once more, for a token fed back from the
# encrypted argmax: that token reaches block 0 as the landing of the feedback's bootstrap (read
# off the capture's own deliberate refreshes), not as the fresh encryption the capture saw. Same
# recipe, same capture; the exit must equal block 0's, or block 1's plan would not bind.
# Written as block_0_feedback_placement.json next to the plan.
#
# The 1024-context plan (bootstrap_placements/gpt2_decode_ctx1024) binds at every cache length: the capture runs
# with step-scoped names and the general softmax period (IMPL_SCOPED_NAMES=1 SM_PERIODIC=2), the softmax refreshes
# land at 32, where the multi-stage routes past 1024 slots arrive (PLAN_STEP_LANDING; the runtime caps SparseB at 1024
# slots, whose diagonals grow as n^2 / N), no refresh sits in a group ladder (.gp), and the magnitudes are the largest
# of positions 0, 511 and 1023 (scripts/utils/merge_mags.py). PLAN_FALLBACK_CF / PLAN_PACK_CF stay off: they size
# factors for a fixed window, and the softmax refresh inputs grow with the cache (16x the KL, a wrap past 896 keys):
#     python -m perseus.examples.gpt2.run_decode --fake --tokens 1 --argmax --capture $GR --structure-only \
#         --configs $CFG --set CORRECTION_FACTOR=6 (+ the plan's runtime as --set)     (STEPS_T=16 reference)
#     python -m perseus.examples.gpt2.capture_mags $GR --argmax --configs $CFG --set ...
#     FHE_GRAPH_CAPTURE_TOKEN=1023 python -m perseus.examples.gpt2.run_decode --fake --tokens 1024 \
#         --capture $GR1023 --configs $CFG --set ...   (STEPS_T=1024 reference; the same for 511)
#     python scripts/utils/merge_mags.py $GR graphs/gpt2_decode_ctx1024 $GR511 $GR1023
#     bash python/perseus/examples/gpt2/make_plan.sh graphs/gpt2_decode_ctx1024 gpt2_decode_ctx1024 (then argmax)
set -euo pipefail
# Runs from the repository root (graphs/, bootstrap_placements/); a GRAPH_DIR that exists from the caller's
# directory is taken as given.
PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; REPO="$(dirname "$(dirname "$PKG")")"
GRAPH_DIR="${1:?graph dir (block_<b>/graph.json)}"
OUT_NAME="${2:?out name under bootstrap_placements/}"
STAGE="${3:-blocks}"
if [[ -d "$GRAPH_DIR" && ! -d "$REPO/$GRAPH_DIR" ]]; then GRAPH_DIR="$(cd "$GRAPH_DIR" && pwd)"; fi
cd "$REPO"
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$(dirname "$PKG")${PYTHONPATH:+:$PYTHONPATH}"
_venv="$(dirname "$(dirname "$PKG")")/.venv/bin/python"
[ -x "$_venv" ] || _venv=python3
export PYTHON="${PYTHON:-$_venv}"
# redundant refreshes are pruned from every stage's plan (PLAN_PRUNE=0 keeps them)
export PLAN_PRUNE="${PLAN_PRUNE-1}"
# dense refreshes the capture tagged real take the real-payload route (the plan runs with FIDESLIB_BTS_REAL=1), and
# raise drops stay within the variants the runtime builds (FIDESLIB_BTS_RAISE_DROPS=1,3,5); PLAN_REAL_ROUTE=0 and
# PLAN_RAISE_DROP_SET= lift them
export PLAN_REAL_ROUTE="${PLAN_REAL_ROUTE-1}" PLAN_RAISE_DROP_SET="${PLAN_RAISE_DROP_SET-1,3,5}"
# a deg-2 value read only by products / key switches gets its pending rescale realized once (planner
# _shared_candidates) instead of one rescale per consumer; PLAN_SHARED_REALIZE= turns it off
export PLAN_SHARED_REALIZE="${PLAN_SHARED_REALIZE-1}"
# a dense plan (PLAN_SPARSE_SLOTS set and empty) runs every refresh on the dense route, so the
# code's own bootstraps land at the bootstrap level whatever route they took in the capture
if [[ -n "${PLAN_SPARSE_SLOTS+x}" && -z "$PLAN_SPARSE_SLOTS" ]]; then
    export PLAN_DELIBERATE_CLAMP0="${PLAN_DELIBERATE_CLAMP0-1}"
fi
stamp() {  # stamp <plan file...>: the capture contract, so the run refuses a mismatched env
    "$PYTHON" - "$GRAPH_DIR" "$@" <<'PY'
import json, os, sys
from perseus.plan import contract
g, ps = sys.argv[1], sys.argv[2:]
try:
    c = json.load(open(os.path.join(g, "capture_env.json")))
except OSError:
    c = None
if c is not None and os.environ.get("PLAN_SPARSE_SLOTS", "512,1") == "":
    # dense plan from any capture (routing is a plan-time choice): it runs without sparse keys
    c["env"].update(SPARSE_AUTO="0", SPARSE_BTS_SLOTS="0")
for p in ps:
    if c is not None:
        contract.stamp_file(p, c)
    d = json.load(open(p))
    print(p, "placements:", len(d.get("placements", d.get("bootstraps", []))))
PY
}
plan_blocks() {  # plan_blocks <graph dir> <out name> [VAR=value ...]: the blocks' recipe
    local g=$1 o=$2; shift 2
    env GRAPH_DIR="$g" OUT_NAME="$o" \
        MAX_LEVEL="${MAX_LEVEL:-50}" BTS_LEVEL="${BTS_LEVEL:-36}" SRC_LEVEL="${SRC_LEVEL:-36}" \
        CACHE_READ_LEVEL="${CACHE_READ_LEVEL:-36}" PLAN_LEVEL_UNIT="${PLAN_LEVEL_UNIT:-2}" \
        PLAN_CF_MAX="${PLAN_CF_MAX:-20}" PLAN_NO_PRESCALE="${PLAN_NO_PRESCALE:-1}" \
        PLAN_ACC_CHAIN="${PLAN_ACC_CHAIN-n32}" PLAN_MAG_SAFETY="${PLAN_MAG_SAFETY:-2}" \
        PLAN_HINT_ENV_VETO="${PLAN_HINT_ENV_VETO:-1}" \
        PLAN_SPARSE_SLOTS="${PLAN_SPARSE_SLOTS-512,1}" PLAN_SPARSE_BTS_OUT="${PLAN_SPARSE_BTS_OUT-1:26,512:36}" \
        "$@" bash "$PKG/plan/run_bootstrap_all_blocks.sh"
}
if [ "$STAGE" = feedback ]; then
    B0="bootstrap_placements/$OUT_NAME/block_0_placement.json"
    [ -f "$B0" ] || { echo "no $B0 (plan the blocks first)"; exit 1; }
    read -r ENTRY_LEVEL ENTRY_DEG < <("$PYTHON" -c 'import sys; from perseus.plan.placer.planner import fed_back_entry
print(*fed_back_entry(sys.argv[1]))' "$GRAPH_DIR/block_0/graph.json")
    TMP="$(mktemp -d "$GRAPH_DIR/../_feedback_XXXX")"; ln -s "$(cd "$GRAPH_DIR/block_0" && pwd)" "$TMP/block_0"
    cp "$GRAPH_DIR/capture_env.json" "$TMP/" 2>/dev/null || true
    # alone, block 0 is the final block, whose exit the ILP caps; in the chain it is not
    [ "${PLAN_PLACER:-}" = ilp ] && export PLAN_ILP_FREE_EXIT=1
    # FEEDBACK_ENTRY_LEVEL/DEG override the capture-derived entry (a bootstrap landing that differs from the capture)
    plan_blocks "$TMP" "${OUT_NAME}_feedback" FIRST_ENTRY_LEVEL="${FEEDBACK_ENTRY_LEVEL:-$ENTRY_LEVEL}" FIRST_ENTRY_DEG="${FEEDBACK_ENTRY_DEG:-$ENTRY_DEG}"
    FB="bootstrap_placements/${OUT_NAME}_feedback/block_0_placement.json"
    exits() { "$PYTHON" - "$B0" "$FB" <<'PY'
import json, sys
a, b = (json.load(open(p))["summary"] for p in sys.argv[1:])
key = lambda s: (s["exit_var"], s["exit_level"], s.get("exit_deg") or 1)
if key(a) != key(b):
    sys.exit(f"feedback entry moves block 0's exit {key(a)} -> {key(b)}: block 1's plan would not bind")
PY
    }
    if ! exits; then
        # alone, block 0 loses a refresh the cut placed for the blocks after it: again on block 0's own placements
        echo "again on block 0's placements"
        mkdir "$TMP/keep"; cp "$B0" "$TMP/keep/"
        KEEP_RAISE=$("$PYTHON" -c 'import json, sys; print(",".join(f"{k}:{v}" for k, v in (json.load(open(sys.argv[1])).get("raise_drop") or {}).items()))' "$B0")
        rm -rf "bootstrap_placements/${OUT_NAME}_feedback"
        plan_blocks "$TMP" "${OUT_NAME}_feedback" FIRST_ENTRY_LEVEL="${FEEDBACK_ENTRY_LEVEL:-$ENTRY_LEVEL}" \
            FIRST_ENTRY_DEG="${FEEDBACK_ENTRY_DEG:-$ENTRY_DEG}" PLAN_KEEP_PLACEMENTS="$TMP/keep" PLAN_RAISE_PRESET="$KEEP_RAISE"
        exits
    fi
    cp "$FB" "bootstrap_placements/$OUT_NAME/block_0_feedback_placement.json"
    rm -rf "$TMP" "bootstrap_placements/${OUT_NAME}_feedback"
    echo "feedback entry: level $ENTRY_LEVEL deg $ENTRY_DEG"
    stamp "bootstrap_placements/$OUT_NAME/block_0_feedback_placement.json"
    exit 0
fi
if [ "$STAGE" = argmax ]; then
    # CutMax is the capture's last stage (n_layers + 1: GPT-2's 13, Whisper's decoder's 7), the tail the one before
    CM="${ARGMAX_BLOCK:-$(find "$GRAPH_DIR" -maxdepth 1 -name 'block_*' -printf '%f\n' | sed 's/^block_//' | sort -n | tail -1)}"
    TL=$((CM - 1))
    [ -d "$GRAPH_DIR/block_$CM" ] || { echo "no $GRAPH_DIR/block_$CM (capture with --argmax)"; exit 1; }
    TAIL="bootstrap_placements/$OUT_NAME/block_${TL}_placement.json"
    [ -f "$TAIL" ] || { echo "no $TAIL (plan the blocks first)"; exit 1; }
    read -r ENTRY_LEVEL ENTRY_DEG < <("$PYTHON" -c 'import json,sys; s=json.load(open(sys.argv[1]))["summary"]; print(s["exit_level"], s.get("exit_deg") or 1)' "$TAIL")
    TMP="$(mktemp -d "$GRAPH_DIR/../_argmax_XXXX")"; ln -s "$(cd "$GRAPH_DIR/block_$CM" && pwd)" "$TMP/block_$CM"
    cp "$GRAPH_DIR/capture_env.json" "$TMP/" 2>/dev/null || true
    # PLAN_ARGMAX_MINCUT=1: the argmax on the min-cut placer without raise drops, whatever placer and raise drops the
    # blocks take (no plan prices the one-hot's noise)
    if [ "${PLAN_ARGMAX_MINCUT:-}" = 1 ]; then
        unset PLAN_PLACER PLAN_QUALITY_WEIGHT PLAN_ILP_TIEBREAK PLAN_RAISE_SEARCH PLAN_RAISE_DROP_BASE PLAN_PACK_CF
        export PLAN_RAISE_DROP_MAX=0 PLAN_RAISE_ROUTES=0
    fi
    env GRAPH_DIR="$TMP" OUT_NAME="${OUT_NAME}_argmax" PLAN_DISSOLVE_HINTS=1 PLAN_HARD_ENV_CAP=1 \
        FIRST_ENTRY_LEVEL="${FIRST_ENTRY_LEVEL:-$ENTRY_LEVEL}" FIRST_ENTRY_DEG="${FIRST_ENTRY_DEG:-$ENTRY_DEG}" \
        MAX_LEVEL="${MAX_LEVEL:-50}" BTS_LEVEL="${BTS_LEVEL:-36}" SRC_LEVEL="${SRC_LEVEL:-36}" \
        CACHE_READ_LEVEL="${CACHE_READ_LEVEL:-36}" PLAN_LEVEL_UNIT="${PLAN_LEVEL_UNIT:-2}" \
        PLAN_CF_MAX="${PLAN_CF_MAX:-20}" PLAN_NO_PRESCALE="${PLAN_NO_PRESCALE:-1}" \
        PLAN_ACC_CHAIN="${PLAN_ACC_CHAIN-n32}" PLAN_MAG_SAFETY="${PLAN_MAG_SAFETY:-2}" \
        PLAN_SPARSE_SLOTS="${PLAN_SPARSE_SLOTS-512,1}" PLAN_SPARSE_BTS_OUT="${PLAN_SPARSE_BTS_OUT-1:26,512:36}" \
        bash "$PKG/plan/run_bootstrap_all_blocks.sh"
    cp "bootstrap_placements/${OUT_NAME}_argmax/block_${CM}_placement.json" "bootstrap_placements/$OUT_NAME/"
    rm -rf "$TMP" "bootstrap_placements/${OUT_NAME}_argmax"
    stamp "bootstrap_placements/$OUT_NAME/block_${CM}_placement.json"
    exit 0
fi
# block 0's feedback variant is derived from this block 0: a replan invalidates it
rm -f "bootstrap_placements/$OUT_NAME/block_0_feedback_placement.json"
# BLOCKS_ENTRY_LEVEL/DEG pin block 0's entry (the runtime encrypts the first token at the probed bootstrap landing,
# deg 1); unset = capture-derived
if [ -n "${BLOCKS_ENTRY_LEVEL:-}" ]; then
    plan_blocks "$GRAPH_DIR" "$OUT_NAME" FIRST_ENTRY_LEVEL="$BLOCKS_ENTRY_LEVEL" FIRST_ENTRY_DEG="${BLOCKS_ENTRY_DEG:-1}"
else
    plan_blocks "$GRAPH_DIR" "$OUT_NAME"
fi
stamp bootstrap_placements/"$OUT_NAME"/block_*_placement.json
