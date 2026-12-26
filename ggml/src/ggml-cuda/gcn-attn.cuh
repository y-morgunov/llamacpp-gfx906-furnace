#pragma once
#include "common.cuh"

// Attention of a prompt batch for gfx906: 256 values per head, 2 KV heads with 8 query heads each, fp16 K and V, and a mask that
// leaves each query a part of the cells. Eight neighbouring queries share the reads of K and V: the blocks of four cells that
// any of them takes are sorted by the set of queries that take them and dealt to packs of 16 blocks, a key per lane, so the
// queries that take nothing of a pack skip it. A row is a group of queries with one KV head.
struct ggml_cuda_fa_args {
    const char * q;       // F32 [256, T, 16]
    int64_t      sqt, sqh;
    const char * k;       // F16 [256, 2, cells], contiguous
    const char * v;
    const char * mask;    // F16 [cells, T], 0 or -inf
    int64_t      sm;
    float *      y;       // [256, 16, T]
    float        scale;
    int32_t      T, G;    // queries, groups of queries
    int32_t      n_kv;
    int32_t      ng;      // workgroups of fa_values
    int32_t      LP;      // packs reserved for a group of queries
    int32_t      CAP;     // records reserved for a row
    char *       qf;      // [row] FA_QS: queries as fp16, [step][query][head][32 values]
    uint32_t *   ids;     // [G][LP*16] first cell of a block
    uint32_t *   bits;    // [G][LP*16] the cells of it that the queries take, 4 bits each
    uint32_t *   info;    // [G][LP*2] of half a pack: queries that take something | number of its first record << 8
    uint32_t *   np;      // [G] packs
    char *       rec;     // [row][CAP] records, one more for what nobody reads
    uint32_t *   start;   // [ng + 1] row << 16 | half pack: where the workgroups of fa_values start
    float *      part;    // [ng][2][wave] sums of rows that are cut
    uint32_t *   cnt;     // [0] next unit of work, [row] units done, [row][wave] half packs done
};
