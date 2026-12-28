#pragma once
#include "common.cuh"

// Attention of a prompt batch for gfx906: 256 values per head, 2 KV heads with 8 or 12 query heads each (12: a pass with 8 and one with 4), fp16 K and V, and a mask that
// leaves each query a part of the cells. Eight neighbouring queries share the reads of K and V: the blocks of four cells that
// any of them takes are sorted by the set of queries that take them and dealt to packs of 16 blocks, a key per lane, so the
// queries that take nothing of a pack skip it. A row is a group of queries with one KV head.
#define FA_APART 0x80000000u // the cells of some block are not neighbours

struct ggml_cuda_fa_args {
    const int32_t * top;  // [T][st] pools that a query takes: n_top of them in ascending order, -1 for none
    const int32_t * pidx; // [pool][4] cells of a pool
    const int32_t * tail; // [T][3] more cells, n_kv for none
    int32_t      st, n_top, n_kv;
    int32_t      nh, hkv, h0; // query heads, those of a KV head, the first of these in this pass
    const char * q;       // F32 [256, T, nh]
    int64_t      sqt, sqh;
    const char * k;       // F16 [256, 2, cells], contiguous
    const char * v;
    float *      y;       // [256, nh, T]
    float        scale;
    int32_t      T, G;    // queries, groups of queries
    int32_t      ng;      // workgroups of fa_values
    int32_t      LP;      // packs reserved for a group of queries
    int32_t      CAP;     // records reserved for a row
    char *       qf;      // [row] FA_QS: queries as fp16, [step][query][head][32 values]
    int32_t *    cells;   // [G][LP*16][4] cells of a block
    uint32_t *   bits;    // [G][LP*16] those of them that the queries take, 4 bits each
    uint32_t *   info;    // [G][LP*2] of half a pack: queries that take something | number of its first record << 8 | FA_APART
    uint32_t *   np;      // [G] packs | records << 16
    char *       rec;     // [row][CAP] records, one more for what nobody reads
    uint32_t *   start;   // [ng + 1] row << 16 | half pack: where the workgroups of fa_values start, from fa_query
    float *      part;    // [ng][2][wave] sums of rows that are cut
    uint32_t *   cnt;     // [0] next unit of work, [row] units done, [row][wave] half packs done
    const uint64_t * pick; // [T][n_kv/64] cells that a query takes: packs of 64 single cells, one KV head, cells and bits by lane
    char *       qf2;     // qf, start and cnt of the second pass
    uint32_t *   start2, * cnt2;
};

#define FA_TOP 512 // pools of a query at most
#define FA_LP  264

#if defined(GGML_USE_HIP)
size_t ggml_cuda_fa_plan(ggml_cuda_fa_args & a, int n_pool, char * mem); // sizes and places of the buffers, returns the bytes they take
void   ggml_cuda_fa_run(const ggml_cuda_fa_args & a, cudaStream_t stream);
size_t ggml_cuda_fa_plan_cells(ggml_cuda_fa_args & a, char * mem); // the same for the cells of pick, 16 query heads
void   ggml_cuda_fa_run_cells(const ggml_cuda_fa_args & a, cudaStream_t stream);
#endif
