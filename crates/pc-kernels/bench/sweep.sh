#!/bin/bash
# bench/sweep.sh <kbench> [log]: every kernel choice on this card, under a minute; exit 1 when any output word differs
log=${2:-kbench.log}; timeout 120 "$1" 0.02 > "$log" 2>&1; x=$?
head -2 "$log"; grep -E "DIFFERENT|refused|rror" "$log"; sed -n '/^mean time/,$p' "$log"; exit $x
