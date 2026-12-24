#pragma once

#include "common.cuh"

#include <functional>

// prints the nodes of the first graphs to $GGML_CUDA_VM_DUMP
void ggml_cuda_vm_dump(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);

// runs a supported single-token graph as one persistent kernel, GGML_CUDA_VM = number of cards that share the matvecs
bool ggml_cuda_vm_graph_compute(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);

// GGML_CUDA_VM_CHECK=n: compares the first n runs with the regular kernels
void ggml_cuda_vm_check(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);

// GGML_CUDA_VM_CUT=<10*layer + stage>,...: compares inside a layer; run() evaluates cgraph with the regular kernels
void ggml_cuda_vm_cuts(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, const std::function<void()> & run);

// drops weight copies made from [base, base + size)
void ggml_cuda_vm_free_range(const void * base, size_t size);
