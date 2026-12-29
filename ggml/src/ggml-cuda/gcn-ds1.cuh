#pragma once
// one token of deepseek41 on four cards: tables of the kernel, see gcn-ds1-kernel.cuh
#include "gcn-da.cuh"
#include "gcn-iq-layout.h"

#define DS_CARDS 4
#define DS_LAYERS 40
#define DS_SRC   4                          // sources of compressed rows
#define DS_ENG   2                          // layers with an n-gram embedding
#define DS_USED  6
#define DS_VOCAB 129280
#define DS_ROW   1280                       // bytes of a compressed row: key and value [512], index key [128], fp16
#define DS_SINK  20
#define DS_EPS   1e-20f
#define DS_HC_EPS 1e-6f
#define DS_FAR   (DS_USED*5)                // shares of a memory node that a token can need, see iq_first()
#define DS_J     7                          // chunks: 24 mixes, square sums of the input and of the streams

enum : int {
    DS_U = 320,                             // units of 4 dimensions of a card
    DS_R = 112,                             // chunks of 4 rows of the reduced query (80) and the key (32) of a card
};

enum : uint32_t { // exchange area
    DS_X_A   = 0,                           // input of the attention: units [1280]
    DS_X_PA  = DS_X_A   + 10240,            // parts of its sums [60][7]
    DS_X_MA  = DS_X_PA  + 60*7*16,          // sums of the cards [4][7]
    DS_X_E   = DS_X_MA  + 28*16,            // rows of the n-gram tables [2][1536 units]
    DS_X_PG  = DS_X_E   + 2*768*16,
    DS_X_G   = DS_X_PG  + 60*3*16,
    DS_X_R   = DS_X_G   + 12*16,            // reduced query, key [4][112]
    DS_X_CV  = DS_X_R   + 448*16,           // new values and scores of the compressor
    DS_X_CS  = DS_X_CV  + 128*16,
    DS_X_W   = DS_X_CS  + 128*16,           // weights of the index heads
    DS_X_CK  = DS_X_W   + 8*16,             // new index key
    DS_X_Q   = DS_X_CK  + 32*16,            // queries of 16 heads: units
    DS_X_IQ  = DS_X_Q   + 1024*16,          // of the index
    DS_X_SEL = DS_X_IQ  + 1024*16,          // histograms [2][60][22]
    DS_X_CN  = DS_X_SEL + 2*60*22*16,
    DS_X_TOP = DS_X_CN  + 60*16,            // chosen rows [512][2]
    DS_X_S   = DS_X_TOP + 512*8,            // scores [640][16]
    DS_X_V   = DS_X_S   + 640*4*16,         // output of 16 heads: units
    DS_X_O   = DS_X_V   + 1024*16,          // of the first output matrix: units
    DS_X_F   = DS_X_O   + 1024*16,          // input of the experts: units
    DS_X_PF  = DS_X_F   + 10240,
    DS_X_MF  = DS_X_PF  + 60*7*16,
    DS_X_H   = DS_X_MF  + 28*16,            // hidden units of the shared expert
    DS_X_L   = DS_X_H   + 288*16,           // logits of the router
    DS_X_HE  = DS_X_L   + 96*16,            // hidden units of the experts of this card
    DS_X_Y   = DS_X_HE  + 6*288*16,         // output of the experts of every card: units [4][1280]
    DS_X_YH  = DS_X_Y   + 4*1280*8,         // of the two CPUs [2][1280][4]
    DS_X_RQ  = DS_X_YH  + 2*1280*16,        // to the CPUs [layers][4]
    DS_X_HF  = DS_X_RQ  + DS_LAYERS*4*16,   // hidden units of the shares that a pair fetches [30][64 units]
    DS_X_FC  = DS_X_HF  + DS_FAR*64*8,      // blocks that have fetched their part [60]
    DS_X_SIZE = DS_X_FC + 60*16,
};

struct ggml_ds1_batch;
struct ggml_ds1_layer;
struct ds_layer;
struct ggml_cuda_ds1_shared { // for gcn-db.cu
    int              n_layer;
    int              device[DS_CARDS];
    const ds_layer * L[DS_CARDS];
    const float *    norms[DS_CARDS]; // norm weights [2*layers + 1][1280]
    const char *     wout[DS_CARDS];
    const ggml_ds1_layer * layers;
};
bool ggml_cuda_ds1_get_shared(ggml_cuda_ds1_shared & s);
bool ggml_cuda_ds1_begin(const ggml_ds1_batch & b); // the copies of the caches are those before the batch
void ggml_cuda_ds1_end(int last);                   // position of the last token

struct ds_layer { // addresses are on the card itself
    // residual
    uint64_t hcw[2];                        // weights of the mixes for the dimensions of every block [60][24][4 streams][24]
    float    hcs[2][3], hcb[2][24];
    // n-gram embedding: which one, -1 none; Q8_0 [6400 rows] x 6144: 4 keys and the value of the own dimensions; gates [4][5120]
    int32_t  engram;
    int32_t  src;                           // of the compressed rows, -1: window only
    uint64_t eg, egate;
    // attention
    uint64_t wa;                            // Q8_0: 320 rows of q_a, 128 of kv
    uint64_t qn, kn;                        // norm weights
    uint64_t cw;                            // fp16: inputs of a compressed row, rows of 5120
    int32_t  nc;                            // their number / 4: 0, 32 or 64
    int32_t  ratio;
    int32_t  fresh, choose;                 // makes a row; 1: picks rows, + 2: and the blocks for the layers behind, + 4: from these blocks
    uint64_t iw;                            // fp16 8 x 5120: weights of the index heads
    uint64_t qb;                            // Q8_0 8192 x 1280
    uint64_t ib;                            // fp16 4096 x 1280, turned: [64 groups][8][20][64 rows]
    uint64_t ik, ikn, cn;                   // fp16 128 x 512: index key; norm weights
    uint64_t cst;                           // state of the compressor of a pair: values, scores [2][512]
    uint64_t win, rows;                     // last 128 keys, fp16 [128][512]; compressed rows
    uint64_t gwin, grows, gkv, gsc;         // the caches of llama.cpp on the card that owns the layer, or 0
    uint64_t sinks;                         // [16]
    uint64_t oa0, oa1;                      // Q8_0 1024 x 4096
    uint64_t ob;                            // Q8_0 1280 x 8192
    // experts
    uint64_t rt;                            // fp16 96 x 5120
    uint64_t bias, slots, cards;            // [384]: float; place / 256; card, 4: only in host memory
    uint64_t base, fbase;                   // of the places on the card and in host memory
    uint32_t fo[6], fk[7];                  // what the card fetches of a share: where its parts are, in bytes, and where they start in KB of the whole
    uint64_t sh, shd;                       // Q8_0: shared expert: gate and up (576 x 5120), down (1280 x 2304)
    uint32_t sh_up;                         // from gate to up, bytes
    uint32_t share, down;                   // bytes of a share, of its gate and up
    int32_t  tgu, td;
    float    limit, shlimit;
};
