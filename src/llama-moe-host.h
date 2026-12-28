#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

// Threads that compute the experts of a token that are not on the card, while the card computes the others (see ggml_cuda_moe_iface).
// The experts have the layout of the card: gate and up in Q4_K, 2560 -> 640, down in Q5_1, 640 -> 2560
struct llama_moe_host_layer {
    const uint8_t * w[3];     // gate, up, down of expert 0
    size_t          stride[3];
    uint32_t *      req;      // see ggml_cuda_moe_layer
    float *         res;
    uint32_t        tok, seq;
    int32_t         il;
    const uint32_t * stop;    // *stop >= seq: drop the launch
};

struct llama_moe_host_use { // the experts of a token in a layer, the most important one first
    int32_t  il;
    uint32_t ids[10];         // | 1 << 16: they were on the card
};

// a part of the experts of a prompt: those that few tokens use
struct llama_moe_host_batch {
    struct use { int32_t token, row; float weight; };
    const uint8_t *      w[3];       // gate, up, down of expert 0
    size_t               stride[3];
    const float *        x;          // [n_tokens][2560]
    int32_t              n_tokens;
    std::vector<int32_t> experts;
    std::vector<int32_t> first;      // [experts + 1] their first use
    std::vector<use>     uses;
    float *              y;          // [rows][2560] output of the expert times weight
    uint32_t *           done;       // gets seq
    uint32_t             seq;
};

struct llama_moe_host {
    // false: the CPU cannot do it
    static bool supported();

    explicit llama_moe_host(int n_threads); // of a NUMA node, at most one per core
    ~llama_moe_host();

    // the layers of a launch in their order
    void launch(std::vector<llama_moe_host_layer> layers);

    void batch(std::shared_ptr<llama_moe_host_batch> b);

    // moves what the finished launches have used to the end of out
    void used(std::vector<llama_moe_host_use> & out);

    // waits for all launches
    void wait();

private:
    struct impl;
    std::unique_ptr<impl> p;
};

void llama_moe_host_compute_batch(llama_moe_host_batch & b, int n_threads); // for tests

// sum over the n experts e[i] with the weights wt[i], x: 640 x { 4 x int8, scale }; for tests
void llama_moe_host_compute(const llama_moe_host_layer & l, const uint32_t * x, const int32_t * e, const float * wt, int n, float * out);
