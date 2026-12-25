#!/bin/bash
# bench/emu/run.sh: the butterfly designs of bench/bfly.cuh, the row passes with 256-bit accesses (vec) and with a second transpose (rowst), the weight-sum, stored-row, matrix-product, tensor-core conversions (mma.sync, tcgen05), key-dot, paired row-pass and one-launch conversion and key-switch kernels, where dependent kernels wait, kbench's row map, and the column passes taken apart (cols), run on the CPU, a block's threads as fibers; a few min, no GPU
set -e
here=$(cd "$(dirname "$0")" && pwd); t=$(mktemp -d); trap 'rm -rf "$t"' EXIT
cd "$t"; python3 "$here/prep.py" "$here/../../kernels"; cp "$here"/*.h "$here"/*.cpp "$here"/../bfly.cuh "$here"/../ring.cuh "$here"/../colp.cuh .
for f in ${1:-sums store products conv ks deps slab mid rows bfly vec ring rowst cols}; do g++ -std=c++20 -O2 -ffp-contract=off -mfma -DPC_LOGN=16 -DPC_N=65536 -w -I"$t" -I"$here" $EMU_FLAGS $f.cpp -o $f; ./$f > $f.log || { grep -v " 0 wrong" $f.log; echo "$f: wrong words"; exit 1; }; tail -1 $f.log; done
echo ok
