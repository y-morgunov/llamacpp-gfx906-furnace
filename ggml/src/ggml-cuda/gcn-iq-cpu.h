#pragma once
// AVX2 kernels for the experts in the layout of gcn-iq-layout.h; Q2_K: only down
#include "gcn-iq-layout.h"
#include <cstddef>
#include <immintrin.h>

#define IQK __attribute__((target("avx2,fma,f16c,bmi,bmi2,pclmul")))
#define IQKI IQK static inline __attribute__((always_inline))

struct alignas(64) iqk_tab {
    uint64_t g2xxs[256], g2xs[512], g2s[1024], g1s[2048]; // g1s: + 1
    uint32_t g3xxs[256];
    int16_t  sc[16][16];     // 2*s + 1
    int16_t  sc2[256][16];   // low nibble: first 16 weights, high: the others
};
extern iqk_tab iqk_t;
void iqk_init();

struct alignas(64) iqk_vec { // activations: int8, a scale for 256, sums of 32
    int8_t  q[IQ_NE];
    int32_t s32[IQ_NE/32];
    float   d[IQ_NE/256];
};
IQK void iqk_quant(const float * v, int K, iqk_vec & x);

// rows r0 .. r0 + n of a stack of rows of gate or up: y[0 .. n)
IQK void iqk_rows(int t, const uint8_t * w, int r0, int n, const iqk_vec & x, float * y);
// the columns of a share of down times 256 activations: y[r0 .. r0 + n) += scale*product
IQK void iqk_cols(int t, const uint8_t * cols, int r0, int n, const iqk_vec & x, float * y, float scale);
