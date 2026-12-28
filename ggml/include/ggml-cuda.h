#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#ifdef GGML_USE_HIP
#define GGML_CUDA_NAME "ROCm"
#define GGML_CUBLAS_NAME "hipBLAS"
#elif defined(GGML_USE_MUSA)
#define GGML_CUDA_NAME "MUSA"
#define GGML_CUBLAS_NAME "muBLAS"
#else
#define GGML_CUDA_NAME "CUDA"
#define GGML_CUBLAS_NAME "cuBLAS"
#endif
#define GGML_CUDA_MAX_DEVICES       16

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_cuda_init(int device);

GGML_BACKEND_API bool ggml_backend_is_cuda(ggml_backend_t backend);

// device buffer
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device);

// conduct allreduce operation between devices
GGML_BACKEND_API bool ggml_backend_cuda_allreduce_tensor(ggml_backend_t * backends, struct ggml_tensor ** tensors, size_t n_backends);

// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type(void);

GGML_BACKEND_API int  ggml_backend_cuda_get_device_count(void);
GGML_BACKEND_API void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size);
GGML_BACKEND_API void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total);

GGML_BACKEND_API bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size);
GGML_BACKEND_API void ggml_backend_cuda_unregister_host_buffer(void * buffer);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_cuda_reg(void);

// Experts of MoE layers that are partly on the card, if one launch computes a token: the host has the others and takes part.
// A GGML_OP_GET_ROWS with this op param reads the slots of the experts from a table on the card, -1: not there
#define GGML_CUDA_MOE_LOOKUP 0x4D6F4531

struct ggml_cuda_moe_layer {
    const void * table;     // slots of the experts of the layer
    uint32_t *   req;       // 5 x { expert | card has it << 16, weight, expert, weight and tok in the low byte }, at byte 128 the input: 640 x { 4 x int8, scale and tok }
    float *      res;       // weighted sum of the others, 16 words earlier: seq when it is there
    uint32_t     tok, seq;
    const uint32_t * stop;  // *stop >= seq: nobody needs the launch any more, its requests may never come
};

// a card that computes a part of the missing experts of a layer for the card of the layer, in prompts
struct ggml_cuda_moe_part {
    ggml_backend_t  backend;
    const void *    bank[3]; // its experts: gate, up, down
    const int32_t * places;  // expert -> place there, -1: not on this card. Stays as it is while the kernels run
};

// what the host adds to such a layer, all of it in host memory
struct ggml_cuda_moe_host {
    const float *    x;      // inputs of the experts, [n_tokens][2560], there already
    const float *    y;      // outputs of the experts that the CPU computes, times their weights: [rows][2560], nullptr: none
    const int32_t *  rows;   // [n_tokens + 1] first row of a token
    const uint32_t * done;   // gets seq when y is complete
    uint32_t         seq;
};

struct ggml_cuda_moe_iface {
    void * ctx;
    // the regular kernels have come to the lookup, they need all experts of src[1] on the card
    void (*lookup)(void * ctx, struct ggml_tensor * node);
    // changes of the tables of the card since the last launch: pairs of a place behind *base and its slot
    // launch: number of this one, running: launches before it that the card is not done with
    int  (*changes)(void * ctx, const void * table, const void ** base, int32_t * pairs, int max, int64_t launch, int running);
    // the layers of the next launch in their order
    void (*launch)(void * ctx, const struct ggml_cuda_moe_layer * layers, int n);
};

#ifdef  __cplusplus
}
#endif
