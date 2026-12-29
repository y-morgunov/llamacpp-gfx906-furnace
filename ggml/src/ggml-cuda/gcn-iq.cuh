#pragma once
#include "common.cuh"

// Expert FFN (gate, up, SiLU, down) of deepseek41 for gfx906 with the low-bit formats of the GGUF.
// The experts have a layout of their own, the CPU reads the same bytes (llama-iq-host.h). It has the size of the GGUF one:
// a row is K/32 groups, field after field, then the fp16 factors of 256 weights, padded to 4 bytes.
//   IQ1_S    a: 4 x idx8              b: u16 with 4 x 3 idx bits, 3 scale, 1 shift
//   IQ2_XXS  a: 4 x idx8, 4 x 7 signs, 4 scale
//   IQ2_XS   a: 4 x (9 idx, 7 signs)  b: 2 x 4 scale
//   IQ2_S    a: 4 x idx8, 4 x 8 signs b: 4 x 2 idx bits  c: 2 x 4 scale
//   IQ3_XXS  a: 8 x idx8              b: 4 x 7 signs, 4 scale
//   Q2_K     a: 2 words of 16 weights, bits 2k of byte i: weight 4k + i  b: 2 x (4 scale, 4 minimum)  factors: scale, minimum
enum iq_type { IQ_1S, IQ_2XXS, IQ_2XS, IQ_2S, IQ_3XXS, IQ_2K, IQ_N };

struct iq_fmt { int a, b, c, d; }; // bytes of the fields for 32 weights, of the factors for 256
static constexpr __host__ __device__ __forceinline__ iq_fmt iq_format(const int t) {
    return t == IQ_1S ? iq_fmt {4, 2, 0, 2} : t == IQ_2XXS ? iq_fmt {8, 0, 0, 2} : t == IQ_2XS ? iq_fmt {8, 1, 0, 2} :
           t == IQ_2S ? iq_fmt {8, 1, 1, 2} : t == IQ_3XXS ? iq_fmt {8, 4, 0, 2} : iq_fmt {8, 2, 0, 4};
}
static constexpr __host__ __device__ __forceinline__ uint32_t iq_row(const int t, const int K) {
    const iq_fmt f = iq_format(t);
    return (K/32*(f.a + f.b + f.c) + K/256*f.d + 3) & ~3;
}
int  ggml_cuda_iq_type(ggml_type type);                                                    // -1: none of these
void ggml_cuda_iq_pack(ggml_type type, const void * src, void * dst, int64_t K, int64_t rows); // from the GGUF layout

#define IQ_NE   5120
#define IQ_FF   2304
#define IQ_NEXP 384
#define IQ_USED 6
#define IQ_TN   64          // tokens of a tile
#define IQ_XK   (IQ_NE/64)  // steps of 64 values
#define IQ_QK   (IQ_FF/64)

struct iq_tile {
    uint32_t place, first, count, store; // expert in the stack, first token in order[], tokens, where its activations start
};

struct ggml_cuda_iq_args {
    const float *   x;       // [NE, T]
    int64_t         s1;      // token stride of x in floats
    const int32_t * ids;     // [n_used, T]
    const int32_t * slot_of; // places of the experts in the stacks, nullptr: in their order
    int32_t         si1, n_used, T;
    const uint8_t * wg, * wu, * wd;
    int64_t         sgu, sd; // bytes from an expert to the next one
    float *         out;     // [NE, n_used, T]
    // scratch. Activations of a tile: [step][token] lines of 64 values, tokens rounded up to even; pairs of fp16 scales the same way
    char *      xc, * qc;
    char *      xs, * qs;
    uint32_t *  order;       // tokens of the tiles -> token*n_used + slot
    uint32_t *  loc;         // [assignment][2]: store of the tile, place in it | even count << 8
    iq_tile *   tiles;
    uint32_t *  n_tiles;
};

size_t ggml_cuda_iq_scratch(int64_t n_assign);
// skip: experts with a negative place are left out, so are their outputs
void   ggml_cuda_iq_ffn(ggml_cuda_iq_args a, int t_gu, int t_d, void * scratch, cudaStream_t stream, bool skip = false);
bool   ggml_cuda_iq_reduce(const float * experts, const float * weights, float * dst, int64_t n_embd, int64_t n_tokens, int n_used, cudaStream_t stream);
