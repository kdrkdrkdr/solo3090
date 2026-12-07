#!/bin/bash
# Build every CUDA kernel (sm_86 cubin) the engine loads. Linux.
# usage: bash tools/build_cubins.sh [OUT_DIR, default build]   (needs nvcc 12.x on PATH)
set -e
cd "$(dirname "$0")/.."
OUT="${1:-build}"
mkdir -p "$OUT"
for k in attn_int4 dmm glue lmhead step w4a8; do
  echo "[build] $k"
  nvcc -cubin -arch=sm_86 -O3 -std=c++17 -lineinfo -o "$OUT/$k.cubin" "csrc/$k.cu"
done
echo "done: $OUT"
