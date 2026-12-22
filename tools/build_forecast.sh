#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
tmp=$(mktemp -d build/compile-XXXXXXXX)
trap 'rm -rf "$tmp"' EXIT
"${NVCC:-/usr/local/cuda/bin/nvcc}" -std=c++17 -O3 -arch=sm_87 --shared -Xcompiler -fPIC \
    native/forecast.cu -o "$tmp/libforecast.so"
mv "$tmp/libforecast.so" build/libforecast.so
