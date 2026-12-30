#pragma once
#include "common.cuh"

// Attention of deepseek41 for gfx906: 512 values per head, all query heads read the same keys, which are the values too. A token has its own keys,
// up to 128 of a window and up to 512 others. Heads go in groups of 16
#define DA_HD   512
#define DA_WIN  128
#define DA_TOP  512
#define DA_NONE INT32_MIN
#define DA_UNIT 256 // bytes, 32 bits reach 512 GiB: the buffers of a card can be far from each other

struct ggml_cuda_da_args {
    float *         y;     // [nh*512, T] queries without rope; the result without rope
    char *          q;     // fp16 [T][nh/16][128 steps][16 heads][4 values]
    int32_t *       idx;   // [T][nk] rows of the keys in units of DA_UNIT from k, DA_NONE for none
    const char *    k;     // fp16
    float *         s;     // [T][nh/16][nk/128][16 heads][2] largest score of 128 keys, sum of their weights
    char *          p;     // fp16 [T][nh/16][nk/2][16 heads][2 keys]
    const float *   cs;    // [T][32][2] rope
    const float *   sinks; // [nh]
    int32_t         T, nh, nk; // 128 or 640 keys
    float           scale;
};

struct ggml_cuda_da_keys {
    const int32_t * cells; // [T + 127] cells of the window of the first token, then one more for each token; < 0 for none
    const int32_t * top;   // [T][st] rows of the other keys
    const int32_t * vis;   // [T] rows below this can be seen
    int32_t         st, n_top;
    int32_t         kw;    // units from one cell to the next
    int32_t         k0, k1; // the first of the other rows, units from one to the next
};

struct ggml_cuda_da_rope {
    const int32_t * pos;   // [T]
    float           base, freq_scale, ext_factor, attn_factor, low, high;
};

#define DI_Q      8384 // bytes of a query: 32 heads of 128 values, 32 weights
#define DI_BLOCKS 2048
#define DI_RED    1280 // values of a reduced query
#define DI_W      ((size_t) 4096*DI_RED*2)

// The other keys: 512 with the best sum over 32 heads of max(0, q k) w
struct ggml_cuda_di_args {
    const float *   y;        // [32*128, T] queries without rope
    const float *   w;        // [32, T]
    const float *   cs;       // [T][32][2] rope
    const int32_t * vis;      // [T] keys that can be seen
    const char *    k;        // fp16, 128 values every row bytes
    const char *    cand;     // blocks of 8 keys to take from, a bit for each, or null
    char *          cand_out; // the 2048 best ones, or null
    int32_t *       top;      // [T][512], -1 for none
    char *          q;
    int32_t *       s;
    int32_t         T, n, row;
    int32_t         nb;       // bytes of cand for a token, a multiple of 8
};

static inline int32_t ggml_cuda_da_far(const int64_t bytes) {
    GGML_ASSERT(bytes % DA_UNIT == 0 && bytes/DA_UNIT > DA_NONE && bytes/DA_UNIT < INT32_MAX/2);
    return (int32_t) (bytes/DA_UNIT);
}

#if defined(GGML_USE_HIP)
size_t ggml_cuda_di_plan(ggml_cuda_di_args & a, char * mem);
// queries y from the reduced ones in fp16: int8 would change a few of the chosen keys
size_t ggml_cuda_di_x_size(int64_t T);
void   ggml_cuda_di_x(const float * v, int64_t s1, char * x, int T, cudaStream_t stream);
void   ggml_cuda_di_weights(const float * w, uint16_t * dst); // [1280, 4096], host
void   ggml_cuda_di_gemm(const char * w, const char * x, float * y, int T, cudaStream_t stream);
void   ggml_cuda_di_run(const ggml_cuda_di_args & a, cudaStream_t stream);
size_t ggml_cuda_da_plan(ggml_cuda_da_args & a, char * mem); // places of q, idx, s and p, returns their bytes
void   ggml_cuda_da_cs(const ggml_cuda_da_rope & r, float * cs, int T, cudaStream_t stream);
void   ggml_cuda_da_run(const ggml_cuda_da_args & a, const ggml_cuda_da_keys & k, cudaStream_t stream);
#endif
