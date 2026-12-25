#!/bin/bash
# cores.sh KBENCH PC_BENCH OUT [ROUNDS]: the shared memory split of every launch (PC_TUNE_CARVEOUT) on this card: the transform chains
# alone (kbench), then whole refreshes with every output dump compared word for word against the default's. The caller sets
# CUDA_VISIBLE_DEVICES, LD_LIBRARY_PATH and the key switches (B200: PC_KEYS_CACHED=ks,lt,relin,spru PC_EM_FUSE_CACHED=1 KEYS=dense).
# Exit code 0 only when every run ended well and every word matched.
K=$1; P=$2; O=$3; N=${4:-2}; bad=0; mkdir -p "$O"
timeout 120 "$K" 0.05 chain > "$O/chain.log" 2>&1 || bad=1
grep -E "^chain|SMs|DIFFERENT|refused|wrong" "$O/chain.log"
for i in $(seq "$N"); do for c in 0 71 100; do
  mkdir -p "$O/c$c"
  env PC_TUNE_CARVEOUT=$c PC_XDEV_DUMP="$O/c$c" timeout 180 "$P" bts --all --routes stcf,256 --k 1 --reps 20 ${KEYS:+--keys $KEYS} > "$O/c$c.$i.log" 2>&1; rc=$?
  [ $rc = 0 ] || { bad=1; echo "split $c round $i: exit $rc"; grep -E 'DIFFER|verdict|rror|panicked' "$O/c$c.$i.log"; }
  echo "split $c round $i"; grep -E '^\| (stcf|256) ' "$O/c$c.$i.log"
done; done
n=0
for f in "$O"/c0/*.bin; do for c in 71 100; do
  if cmp -s "$f" "$O/c$c/$(basename "$f")"; then n=$((n + 1)); else bad=1; echo "split $c: $(basename "$f") DIFFERS"; fi
done; done
echo "$n dumps equal word for word"; [ $n -gt 0 ] || bad=1
exit $bad
