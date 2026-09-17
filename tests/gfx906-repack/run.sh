#!/bin/bash
# Correctness check for the dense MUL_MAT path of the GCN repack buffer type
# (ggml/src/ggml-cuda/repack-gcn.cu). Compares CPU reference against GPU, and
# the matvec path against the tile GEMM, selected in one binary by
# GGML_CUDA_REPACK_MMV_MAX_TOKENS.
#
# Usage: [BUILD_DIR=<dir>] tests/gfx906-repack/run.sh [device]
# Needs the tree built with GGML_HIP=ON; peak allocation is ~10 MB, so it can
# share a GPU with a running server.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
build=${BUILD_DIR:-$root/build}
dev=${1:-0}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

[ -d "$build/bin" ] || { echo "no $build/bin — build first, or set BUILD_DIR" >&2; exit 1; }

export GGML_CUDA_REPACK_Q8_0=1   # Q8_0 repack is opt-in

g++ -O2 -std=c++17 -I "$root/ggml/include" "$here/test-repack-dense.cpp" -o "$tmp/test" \
    -L "$build/bin" -lggml-base -lggml-cpu -lggml-hip -Wl,-rpath,"$build/bin"

# env, not a bare prefix: a prefix before a shell function is not exported
run() { # keep backend chatter out of the report, show it only on failure
  if ! env "$@" 2> "$tmp/err"; then cat "$tmp/err" >&2; exit 1; fi
}
run "$tmp/test" cpu "$tmp/cpu.bin"
run GGML_CUDA_REPACK_MMV_MAX_TOKENS=8 "$tmp/test" gpu "$tmp/gpu-8.bin" "$dev"
run GGML_CUDA_REPACK_MMV_MAX_TOKENS=1 "$tmp/test" gpu "$tmp/gpu-1.bin" "$dev"

# GPU vs CPU: both quantize activations, so allow quantization-level NMSE
python3 "$here/compare-repack-dense.py" 5e-4 \
    "$tmp/cpu.bin" "$tmp/gpu-8.bin" \
    "$tmp/cpu.bin" "$tmp/gpu-1.bin"
# matvec vs GEMM: same inputs, only the summation order differs
python3 "$here/compare-repack-dense.py" 1e-8 "$tmp/gpu-1.bin" "$tmp/gpu-8.bin"
echo "ALL CHECKS PASSED"
