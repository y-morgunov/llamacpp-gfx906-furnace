#pragma once
#include "common.cuh"

// Sub-blocks of 32 values of a row in memory. Without the spare one, rows of such a length start in few of the memory channels.
// The other lengths, 192 too, stay as they are: the token kernels have fixed strides for them.
template <typename T>
static constexpr __host__ __device__ __forceinline__ T ggml_cuda_repack_nsp(const T n) {
    return (n & (n - 1)) == 0 || n == 24 || n == 48 || n == 96 || n == 384 ? n + 1 : n;
}
