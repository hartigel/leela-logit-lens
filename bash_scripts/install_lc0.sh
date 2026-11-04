#!/bin/bash
# Builds lc0 0.33 (commit d8ce482, the version used in the paper) with lc0's own
# build script into lc0-src/build/release/lc0. Needs meson, ninja and the CUDA toolkit.
#
# onnxruntime is only needed for lc0's ONNX backend, which runs the penultimate-layer
# network of the search experiments.
#
# Extra arguments go to meson, e.g. -Dcc_cuda=100 -Dnative_arch=false to build for
# a B200 on a machine without a GPU.

set -e

ORT=onnxruntime-linux-x64-gpu-1.22.0
curl -sL "https://github.com/microsoft/onnxruntime/releases/download/v1.22.0/$ORT.tgz" | tar -xz
ORT_DIR="$PWD/$ORT"

git clone https://github.com/LeelaChessZero/lc0.git lc0-src
cd lc0-src
git checkout d8ce482
./build.sh -Donnx_libdir="$ORT_DIR/lib" -Donnx_include="$ORT_DIR/include" "$@"
