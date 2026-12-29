#pragma once
// The experts of deepseek41 that are on no card, for gcn-ds1.cu: threads next to each memory node compute them while the cards compute the others
#include "gcn-iq-layout.h"
#include <memory>

#define DS1_NODES 2

struct ds1_host_layer {
    const uint8_t * expert[IQ_NEXP] = {}; // its shares in the memory of this node, see iq_first(); nullptr: it is on a card
    int   gate_up = 0, down = 0;          // IQ_*
    float limit = 0.0f;
};

struct ds1_host_area {                    // exchange with the cards, in the memory of the node
    int        node;
    uint32_t * x;                         // input: [1280][int8 x 4, scale | token]
    uint32_t * req;                       // [layers][16] numbers and weights | token of 6 experts, 1/rms of the input, token, 0, token
    float *    y;                         // sum of the experts of node j: [j][1280][4], the token is in the last one; the half that the cards here need
    void *     clear;                     // no token of a finished launch stays here
    size_t     n_clear;
};

struct ds1_host {
    static bool supported();
    static uint32_t token(uint32_t seq, int il) { return (seq*41u + (uint32_t) il) % 255u + 1u; }

    ds1_host(int n_layer, const ds1_host_area * areas);
    ~ds1_host();

    void layer(int node, int il, const ds1_host_layer & l); // no launch is in flight
    void split(const uint8_t * n);                          // of k shares that a token needs from a node its CPU takes the last n[k]
    void start(uint32_t seq);                               // before the launch
    void finish();                                          // the cards have finished it

private:
    struct impl;
    std::unique_ptr<impl> p;
};
