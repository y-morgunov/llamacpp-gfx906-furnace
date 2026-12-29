#pragma once
#include "common.cuh"

// F32 products C[n*ldc + m] = sum_k A[m*lda + k]*B[n*ldb + k] of prompt batches on gfx906 (expert routers, gates)

// bytes of scratch, 0 when the shape is not for this kernel
size_t ggml_cuda_gcn_f32_scratch(const float * A, const float * B, int64_t M, int64_t N, int64_t K, int64_t lda, int64_t ldb);

void ggml_cuda_gcn_f32_gemm(const float * A, const float * B, float * C, int M, int N, int K, int lda, int ldb, int ldc, void * scratch, cudaStream_t stream);

// one row of A, a wave per token
bool ggml_cuda_gcn_f32_dot(const float * A, const float * B, float * C, int64_t N, int64_t K, int64_t ldb, int64_t ldc, cudaStream_t stream);
