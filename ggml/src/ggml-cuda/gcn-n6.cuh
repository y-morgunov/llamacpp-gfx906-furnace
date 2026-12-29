#pragma once
#include "common.cuh"

// One launch for up to four tokens through a run of layers of NemoChonk: gated delta net with three reflections, shared and routed
// experts, three residual streams. The blocks stay on the card and meet at a barrier between the stages
#define N6_MAXT 4
#define N6_MAXL 24

enum : uint32_t {
    N6_GDP = 1, // recurrent layer; without it the output of the attention is given
    N6_MOE = 2,
    N6_FFN = 4,
};

struct ggml_cuda_n6_layer {
    uint32_t kind, pad;
    float    ra[3], rm[3], rf[3];           // read weights of the attention, the experts, the FFN
    float    ma[9], wa[3], mf[9], wf[3];    // mix and write weights
    uint64_t na, nm, nf;                    // norm weights
    struct { uint64_t w; int32_t rows, at; } in[6]; // q, k, v, beta, alpha, gate and their places in the output
    uint64_t wo, conv, dt, a, ns, r, s;     // r, s: caches
    uint64_t router, bias, ld, lu, nr, ue, de, us, ds;
};

struct ggml_cuda_n6_args {
    const ggml_cuda_n6_layer * L;
    const float *   in;     // [3072, 3, T], embd: [3072, T] for all streams
    const float *   u;      // output of the attention of the first layer
    float *         out;    // streams [3072, 3, T], may be nullptr
    float *         y;      // input of the next block [3072, T] with its norm, may be nullptr
    uint64_t        ny;
    const int32_t * cell;   // state to read
    char *          x;      // exchange, ggml_cuda_n6_size()
    uint32_t *      bar;    // two counters, generation
    uint32_t *      abort;  // host
    uint64_t *      prof;   // host, clock after every stage
    float           ry[3];
    float           eps, g_min, scale; // of the norms, least log of the decay, of the expert weights
    int32_t         n, T, head, embd;  // head: state to write
    int32_t         size, keep;        // the state before the last k tokens goes to head + k*size, k <= keep
};

#if defined(GGML_USE_HIP)
size_t   ggml_cuda_n6_size();
void     ggml_cuda_n6_run(const ggml_cuda_n6_args & a, cudaStream_t stream);
bool     ggml_cuda_n6_supported(const ggml_tensor * op);
void     ggml_cuda_n6(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void     ggml_cuda_n6_check(const ggml_cuda_n6_state & st); // aborts if a launch has timed out
#endif
