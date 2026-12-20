# Shared setup of the result runs: the data paths from the repo root, the GPU (GPU=<index>, the device the run may
# use), optional helper GPUs (REMOTE=<index>[,<index>...]: the multi-GPU split of the prefills and the decodes, numbered
# 1, 2, ... in PC_REMOTE_DEVICE), and an optional NUMA binding (NODE=host node, MEMS=its memory nodes) so the host side
# runs next to the GPU.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONUNBUFFERED=1
source scripts/local_env.sh
# GPU defaults to the caller's first visible device; a GPU outside a set CUDA_VISIBLE_DEVICES is refused
: "${GPU:=${CUDA_VISIBLE_DEVICES%%,*}}"; : "${GPU:=0}"
case ",${CUDA_VISIBLE_DEVICES:-$GPU}," in *",$GPU,"*) ;;
    *) echo "GPU=$GPU is outside CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >&2; exit 1 ;; esac
if [ -n "${REMOTE:-}" ]; then
    seen=",$GPU,"; ord=""; n=0
    for r in ${REMOTE//,/ }; do
        case ",${CUDA_VISIBLE_DEVICES:-$REMOTE}," in *",$r,"*) ;;
            *) echo "REMOTE=$r is outside CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >&2; exit 1 ;; esac
        case "$seen" in *",$r,"*) echo "REMOTE=$REMOTE: GPU $r is used twice (GPU=$GPU)" >&2; exit 1 ;; esac
        seen="$seen$r,"; n=$((n + 1)); ord="${ord:+$ord,}$n"
    done
    export CUDA_VISIBLE_DEVICES="$GPU,$REMOTE" PC_REMOTE_DEVICE="$ord"
else
    export CUDA_VISIBLE_DEVICES="$GPU"
fi
PY=${PYTHON:-python}
bind() { if [ -n "${NODE:-}" ]; then numactl --cpunodebind="$NODE" --membind="${MEMS:-$NODE}" "$@"; else "$@"; fi; }
