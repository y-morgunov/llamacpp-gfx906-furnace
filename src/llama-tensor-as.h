#pragma once

#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <thread>
#include <vector>

// a matrix as Q8_0 or F32, buf holds it if it has another type
static inline const void * llama_tensor_as(ggml_type type, ggml_type src_type, const void * data, int64_t K, int64_t R, std::vector<uint8_t> & buf) {
    if (src_type == type) {
        return data;
    }
    const size_t row = ggml_row_size(type, K), src = ggml_row_size(src_type, K);
    buf.resize(row*R);
    std::atomic<int64_t> next{0};
    std::vector<std::thread> v;
    for (unsigned i = 0; i < std::max(1u, std::thread::hardware_concurrency()/2); ++i) {
        v.emplace_back([&]() {
            std::vector<float> x(K);
            for (int64_t r0; (r0 = next.fetch_add(32)) < R; ) {
                for (int64_t r = r0; r < std::min(R, r0 + 32); ++r) {
                    const char * p = (const char *) data + r*src;
                    if (src_type == GGML_TYPE_F32) {
                        memcpy(x.data(), p, K*sizeof(float));
                    } else {
                        ggml_get_type_traits(src_type)->to_float(p, x.data(), K);
                    }
                    if (type == GGML_TYPE_F32) {
                        memcpy(buf.data() + r*row, x.data(), row);
                    } else {
                        ggml_quantize_chunk(type, x.data(), buf.data() + r*row, 0, 1, K, nullptr);
                    }
                }
            }
        });
    }
    for (auto & h : v) {
        h.join();
    }
    return buf.data();
}
