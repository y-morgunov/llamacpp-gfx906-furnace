#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <memory>

// rows of a table that stays in its file: random reads past the page cache, the rows read before are kept in memory
struct llama_rows {
    // fd: any descriptor of the file, offs: where the table starts. LLAMA_ROWS_MIB: memory for the rows, LLAMA_ROWS_DEPTH: reads at once
    llama_rows(int fd, size_t offs, ggml_type type, int64_t n_embd, int64_t n_rows);
    ~llama_rows();

    void ahead(const int32_t * rows, size_t n);          // start reading, returns at once
    void get(const int32_t * rows, size_t n, float * out); // waits for the rows; out: [n_embd, n]
    void get_raw(const int32_t * rows, size_t n, void * out); // the same without conversion

    size_t capacity() const; // rows in memory

    struct stats {
        int64_t n_get  = 0; // rows asked for
        int64_t n_read = 0; // reads of the file
        int64_t t_wait = 0; // us in get() until the rows were there
    };
    stats get_stats() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
