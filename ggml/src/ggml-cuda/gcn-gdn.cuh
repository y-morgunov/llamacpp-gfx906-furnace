#pragma once
#include "common.cuh"

// Gated delta net of one sequence for gfx906: 16 heads of q and k, 32 heads of v, 128 keys and values.
// From the projections of the tokens to the read-out of the state
#define GDN_HK 16
#define GDN_HV 32
#define GDN_D  128
#define GDN_C  (GDN_D*(2*GDN_HK + GDN_HV)) // channels of the convolution: q, k, v
#define GDN_CF 128  // bytes of the scalars of a head and four tokens
#define GDN_WAVES 240

struct ggml_cuda_gdn_args {
    const float * x;           // [GDN_C, T], stride sx
    const float * w;           // [4, GDN_C]
    const float * r;           // inputs of the convolution before the first token: channel c, token t at c*rc + t*rt
    const float * g, * b;      // [32, T] logs of the decay, betas
    const float * s;           // [128, 128, 32]
    const float * pk, * pv, * pgb; // tokens to replay first: k [128, 16, P], v [128, 32, P], g [32, P] and b [32, P]
    const int   * n_rep;       // their number, nullptr for none
    float *       y;           // [128, 32, T]
    float *       r_out;       // as r
    float *       s_out;
    char *        kq;          // [16][4*nb] k, q
    char *        v;           // [32][nb][128][4]
    char *        cf;          // [32][nb] GDN_CF
    uint32_t *    flag;        // [256]
    int32_t       sx, rc, rt;
    int32_t       T, nb, nc;   // tokens, fours of them, chunks of fours
    int32_t       P;           // rows of pk
    int32_t       share;       // fours of a wave
    float         eps;         // of the norms of q and k
};

#if defined(GGML_USE_HIP)
size_t ggml_cuda_gdn_plan(ggml_cuda_gdn_args & a, char * mem);
void   ggml_cuda_gdn_run(const ggml_cuda_gdn_args & a, cudaStream_t stream);
#endif
