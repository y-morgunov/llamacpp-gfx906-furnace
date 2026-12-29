#pragma once
// arithmetic of the gated delta net, for gcn-gdp.cu and gcn-n6.cu
#include "gcn-gdp.cuh"
#include "gcn-q8.cuh"

#if defined(GGML_USE_HIP) && defined(GCN)
template <typename T>
static __device__ __forceinline__ void gdp_store(void * p, const T x) {
    *(__attribute__((address_space(1))) T *) p = x;
}
static __device__ __forceinline__ float gdp_exp2(const float x) {
    float e;
    asm("v_exp_f32 %0, %1" : "=v"(e) : "v"(x));
    return e;
}
static __device__ __forceinline__ float gdp_rcp(const float x) {
    float e;
    asm("v_rcp_f32 %0, %1" : "=v"(e) : "v"(x));
    return e;
}
static __device__ __forceinline__ float gdp_rsq(const float x) {
    float e;
    asm("v_rsq_f32 %0, %1" : "=v"(e) : "v"(x));
    return e;
}
static __device__ __forceinline__ float gdp_sigmoid(const float x) {
    return gdp_rcp(1.0f + gdp_exp2(x*-1.44269504f));
}
static __device__ __forceinline__ int gdp_half2(const float a, const float b) {
    uint32_t x, y, r;
    asm("v_cvt_f16_f32 %0, %1" : "=v"(x) : "v"(a));
    asm("v_cvt_f16_f32 %0, %1" : "=v"(y) : "v"(b));
    asm("v_pack_b32_f16 %0, %1, %2" : "=v"(r) : "v"(x), "v"(y));
    return r;
}
// acc + k*s, k is the low or the high half of a register
template <int HI>
static __device__ __forceinline__ float gdp_mix(const float acc, const int k, const float s) {
    float r;
    if constexpr (HI) {
        asm("v_fma_mix_f32 %0, %1, %2, %3 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "=v"(r) : "v"(k), "v"(s), "v"(acc));
    } else {
        asm("v_fma_mix_f32 %0, %1, %2, %3 op_sel_hi:[1,0,0]" : "=v"(r) : "v"(k), "v"(s), "v"(acc));
    }
    return r;
}

// Sums over the lanes: of a wave, in lane 63, and of eight neighbours, in each of them. The nop is for a write right before the block
#define GDP_DPP(r, c, rows) "v_add_f32_dpp %" #r ", %" #r ", %" #r " " c " row_mask:" rows " bank_mask:0xf\n"
#define GDP_DPP4(c, rows)  GDP_DPP(0, c, rows) GDP_DPP(1, c, rows) GDP_DPP(2, c, rows) GDP_DPP(3, c, rows)
#define GDP_DPP10(c, rows) GDP_DPP4(c, rows) GDP_DPP(4, c, rows) GDP_DPP(5, c, rows) GDP_DPP(6, c, rows) GDP_DPP(7, c, rows) GDP_DPP(8, c, rows) GDP_DPP(9, c, rows)
static __device__ __forceinline__ void gdp_sum64(float (&a)[10]) {
    asm("s_nop 1\n" GDP_DPP10("quad_perm:[1,0,3,2]", "0xf") GDP_DPP10("quad_perm:[2,3,0,1]", "0xf") GDP_DPP10("row_half_mirror", "0xf")
        GDP_DPP10("row_mirror", "0xf") GDP_DPP10("row_bcast:15", "0xa") GDP_DPP10("row_bcast:31", "0xc")
        : "+v"(a[0]), "+v"(a[1]), "+v"(a[2]), "+v"(a[3]), "+v"(a[4]), "+v"(a[5]), "+v"(a[6]), "+v"(a[7]), "+v"(a[8]), "+v"(a[9]));
}
static __device__ __forceinline__ void gdp_sum8(float (&a)[4]) {
    asm("s_nop 1\n" GDP_DPP4("quad_perm:[1,0,3,2]", "0xf") GDP_DPP4("quad_perm:[2,3,0,1]", "0xf") GDP_DPP4("row_half_mirror", "0xf")
        : "+v"(a[0]), "+v"(a[1]), "+v"(a[2]), "+v"(a[3]));
}
#endif
