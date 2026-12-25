#!/bin/bash
# bench/build.sh <output> [arch list, default "100;120"]: the kernel sweep as one binary (static CUDA runtime); SRC=smallconv.cu: the small conversions alone, SRC=ksmid.cu: the middle launch of a key switch and the column passes, by part
set -e
cd "$(dirname "$0")"
out=${1:?usage: build.sh <output> [arch list]}
g=(); IFS=';' read -ra as <<< "${2:-100;120}"
for a in "${as[@]}"; do g+=(-gencode "arch=compute_$a,code=sm_$a"); done
cuda=${CUDA_HOME:-/usr/local/cuda}
o=$(mktemp --suffix=.o); h=$(mktemp --suffix=.o); c=$(mktemp --suffix=.o); l=$(mktemp --suffix=.o); q=$(mktemp --suffix=.o); trap 'rm -f "$o" "$h" "$c" "$l" "$q"' EXIT
"$cuda/bin/nvcc" -O3 -std=c++17 -DPC_FP_ANYWHERE --use_fast_math "${g[@]}" --threads "${#as[@]}" -c "${SRC:-kbench.cu}" -o "$o"
# both files with PC_FP_ANYWHERE: they share fp64_full()'s one static, and launch.cu may set it first
"$cuda/bin/nvcc" -O3 -std=c++17 -DPC_FP_ANYWHERE "${g[@]}" -c ../kernels/inst/launch.cu -o "$h"
g5=("${g[@]/%arch=compute_100,code=sm_100/arch=compute_100a,code=sm_100a}")  # the tcgen05 conversion, as build.rs
"$cuda/bin/nvcc" -O3 -std=c++17 -DPC_FP_ANYWHERE --use_fast_math "${g5[@]}" -c ../kernels/inst/tc05.cu -o "$c"
objcopy --redefine-sym __cudaLaunchKernel=pc_hook_launch --redefine-sym cudaLaunchKernelExC=pc_hook_launch_ex "$c"
"$cuda/bin/nvcc" -O3 -std=c++17 -DPC_FP_ANYWHERE --use_fast_math "${g[@]}" -c ../kernels/inst/bconv_line.cu -o "$l"
objcopy --redefine-sym __cudaLaunchKernel=pc_hook_launch --redefine-sym cudaLaunchKernelExC=pc_hook_launch_ex "$l"
"$cuda/bin/nvcc" -O3 -std=c++17 -DPC_FP_ANYWHERE --use_fast_math "${g[@]}" -c ../kernels/inst/bconv_quick.cu -o "$q"
objcopy --redefine-sym __cudaLaunchKernel=pc_hook_launch --redefine-sym cudaLaunchKernelExC=pc_hook_launch_ex "$q"
objcopy --redefine-sym __cudaLaunchKernel=pc_hook_launch --redefine-sym cudaLaunchKernelExC=pc_hook_launch_ex "$o"  # as build.rs
g++ "$o" "$h" "$c" "$l" "$q" -o "$out" -static-libstdc++ -static-libgcc -L"$cuda/lib64" -lcudart_static -lpthread -ldl -lrt
