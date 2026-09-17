// Correctness test for the dense MUL_MAT path of the GCN repack buffer type
// (ggml/src/ggml-cuda/repack-gcn.cu, ggml_cuda_mul_mat_repacked).
// Dumps every configuration's output so a driver can diff CPU vs GPU and
// GPU-matvec vs GPU-GEMM (selected by GGML_CUDA_REPACK_MMV_MAX_TOKENS).
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cuda.h"
#include "ggml-cpu.h"
#include <vector>
#include <random>
#include <cstdio>
#include <cstdlib>
#include <cstring>

extern ggml_backend_buffer_type_t ggml_backend_cuda_repack_buffer_type(int device);

struct shape { int k, m; };

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s cpu|gpu <out.bin> [device]\n", argv[0]); return 2; }
    const bool cpu    = strcmp(argv[1], "cpu") == 0;
    const int  device = argc > 3 ? atoi(argv[3]) : 0;
    ggml_backend_t backend = cpu ? ggml_backend_cpu_init() : ggml_backend_cuda_init(device);
    if (!backend) return 3;
    FILE * out = fopen(argv[2], "wb");
    if (!out) return 4;

    // k: 256/1024 hit the padded sub-block plane (n_sub a power of two),
    // 768/512 the unpadded one. m: below/above the Q8_0 ne01>=4096 kernel
    // switch, multiples and non-multiples of the 64-row GEMM tile and of
    // the 8-row matvec block.
    const shape shapes[] = {{256,64},{256,100},{768,512},{1024,1024},{256,4096},{256,4100},{512,4160}};
    const int   cols[]   = {1,2,3,4,7,8,9,16,64}; // spans the MMV_MAX_TOKENS=8 boundary

    int cases = 0;
    for (ggml_type type : {GGML_TYPE_Q8_0, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K})
    for (const shape & s : shapes)
    for (int n : cols) {
        const int k = s.k, m = s.m;
        ggml_init_params params = {4*1024*1024, nullptr, true};
        ggml_context * wc = ggml_init(params), * ctx = ggml_init(params);
        ggml_tensor * w = ggml_new_tensor_2d(wc, type, k, m);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_tensor * y = ggml_mul_mat(ctx, w, x);
        ggml_cgraph * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, y);

        ggml_backend_buffer_type_t buft = cpu ? ggml_backend_get_default_buffer_type(backend)
                                              : ggml_backend_cuda_repack_buffer_type(device);
        if (!buft) return 5;
        ggml_backend_buffer_t wb  = ggml_backend_alloc_ctx_tensors_from_buft(wc, buft);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!wb || !buf) return 6;
        ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        std::mt19937 rng(1234u + 7u*(unsigned)type + 13u*(unsigned)k + 101u*(unsigned)m);
        std::uniform_real_distribution<float> random(-1.0f, 1.0f);
        std::vector<float> weights((size_t)k*m), inputs((size_t)k*n);
        for (auto & v : weights) v = random(rng);
        for (auto & v : inputs)  v = random(rng);
        std::vector<unsigned char> quant(ggml_nbytes(w));
        ggml_quantize_chunk(type, weights.data(), quant.data(), 0, m, k, nullptr);

        ggml_backend_tensor_set(w, quant.data(), 0, quant.size());
        ggml_backend_tensor_set(x, inputs.data(), 0, ggml_nbytes(x));
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return 7;

        std::vector<float> result(ggml_nelements(y));
        ggml_backend_tensor_get(y, result.data(), 0, ggml_nbytes(y));
        int header[] = {(int)type, k, m, n, (int)result.size()};
        fwrite(header, sizeof(header), 1, out);
        fwrite(result.data(), sizeof(float), result.size(), out);

        ggml_backend_buffer_free(buf); ggml_backend_buffer_free(wb);
        ggml_free(ctx); ggml_free(wc); ++cases;
    }
    fclose(out); ggml_backend_free(backend);
    printf("%s: %d cases completed\n", cpu ? "cpu" : "gpu", cases);
    return 0;
}
