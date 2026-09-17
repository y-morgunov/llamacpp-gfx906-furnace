# gfx906 repack correctness tests

Standalone — not wired into `tests/CMakeLists.txt`, so it cannot affect the
normal build.

    cmake -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx906 -DCMAKE_BUILD_TYPE=Release
    cmake --build build -j
    tests/gfx906-repack/run.sh 0

The argument is the device index. `BUILD_DIR` overrides the build directory
(default `build`). If ROCm lives outside the loader's default path, put it on
`LD_LIBRARY_PATH` as you would to run anything else from that build.

315 configurations: 5 quant types (Q8_0, Q3_K, Q4_K, Q5_K, Q6_K) x 7 shapes x 9
column counts. The shapes cover both repack plane layouts (`n_sub` a power of two
or not), output-row counts below, at and above the Q8_0 kernel's 4096 switch, and
non-multiples of both the 64-row GEMM tile and the 8-row matvec block. The column
counts (1, 2, 3, 4, 7, 8, 9, 16, 64) straddle the `GGML_CUDA_REPACK_MMV_MAX_TOKENS`
threshold, so both code paths are exercised against each other.

Three comparisons are reported, each as per-configuration NMSE plus the worst
absolute difference:

| comparison | tolerance | why that bound |
|---|---|---|
| CPU reference vs GPU, threshold 8 | 5e-4 | dominated by activation quantization (CPU q8_K/q8_0, repack kernels q8_1) |
| CPU reference vs GPU, threshold 1 | 5e-4 | same |
| GPU threshold 1 (GEMM) vs 8 (matvec) | 1e-8 | isolates summation order only |

The last line also prints how many configurations are bit-identical. That number
should be the count where both thresholds select the same kernel — with the
defaults, the 4 column counts {1, 9, 16, 64} across all types and shapes, i.e.
140 of 315. A different number means the two paths were not actually compared.
