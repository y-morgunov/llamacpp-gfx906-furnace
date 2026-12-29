#include "gcn-mx.cuh"
#define M4_TN 28 // tokens of a tile
#include "gcn-moe4-kernel.cuh"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "repack-gcn.cuh"

static_assert(M4_TN == 28, "the assembly of mx_stream");

#define MX_XK (MX_NE/64) // steps of 64 values
#define MX_QK (MX_FF/64)

static constexpr size_t mx_group(const int64_t ne0) { return (size_t) (ne0/64)*2176 + (ne0 == MX_FF ? MX_PAD : 0); }
static constexpr size_t MX_SU = (MX_FF/64)*mx_group(MX_NE), MX_SD = (MX_NE/64)*mx_group(MX_FF);

bool ggml_cuda_mx_shape(const ggml_tensor * t) {
    return t->ne[3] == 1 && ((t->ne[0] == MX_NE && t->ne[1] == MX_FF) || (t->ne[0] == MX_FF && t->ne[1] == MX_NE));
}

size_t ggml_cuda_mx_nbytes(const int64_t ne0, const int64_t ne1) { return (size_t) (ne1/64)*mx_group(ne0); }

// A row is int8 with one scale: the exponents of its blocks lie within three of the largest one, the few below that are rounded
void ggml_cuda_mx_repack(const block_mxfp4 * src, uint8_t * dst, const int64_t ne0, const int64_t ne1) {
    static const float val[8] = { 0, 1, 2, 3, 4, 6, 8, 12 };
    const int64_t nb = ne0/32, ns = ne0/64;
    for (int64_t r = 0; r < ne1; r++) {
        uint8_t * g = dst + r/64*mx_group(ne0), * ex = g + ns*2048 + r%64*8;
        int top = 0;
        for (int64_t b = 0; b < nb; b++) {
            top = std::max<int>(top, src[r*nb + b].e);
        }
        for (int64_t b = 0; b < nb; b++) {
            const block_mxfp4 & s = src[r*nb + b];
            const int lag = top - s.e, down = std::max(lag - 3, 0);
            uint8_t code[16];
            for (int c = 0; c < 16; c++) { // no negative zero
                int best = c & 7;
                if (down) {
                    const float v = ldexpf(val[c & 7], -down);
                    for (int k = best = 0; k < 8; k++) {
                        best = fabsf(val[k] - v) < fabsf(val[best] - v) ? k : best;
                    }
                }
                code[c] = best ? best | (c & 8) : 0;
            }
            uint8_t * d = g + b/2*2048 + (b & 1)*1024 + r%64*16;
            for (int k = 0; k < 16; k++) {
                d[k] = code[s.qs[k] & 15] | code[s.qs[k] >> 4] << 4;
            }
            uint32_t * sh = (uint32_t *) (ex + b/8*512);
            *sh = (b%8 ? *sh : 0) | (uint32_t) (3 - std::min(lag, 3)) << b%8*4;
        }
        for (int64_t b = 0; b < nb; b += 8) {
            *(float *) (ex + b/8*512 + 4) = ldexpf(1.0f, top - 127 - 4); // the values are doubled and up to eight times larger
        }
    }
}

#if defined(GGML_USE_HIP) && defined(GCN)
// 64 values, one per lane, as int8 with one scale: the packed word of a quad
static __device__ __forceinline__ uint32_t mx_quant64(const float v, float & d) {
    const float m = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(warp_reduce_max<64>(fabsf(v)))));
    d = m*(1.0f/127.0f);
    return moe_pack_quad((int) rintf(v*(127.0f/fmaxf(m, 1e-30f))));
}
#endif

// quantize the activations and copy them to the places of their experts
static __global__ void __launch_bounds__(256) mx_scatter(const ggml_cuda_moe4_args a) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const int t = blockIdx.x, lane = threadIdx.x & 63, step = blockIdx.y*4 + __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    float d;
    const uint32_t w = mx_quant64(a.x[t*a.s1 + step*64 + lane], d);
    auto line = [&](const int i) MOE_INL {
        const uint32_t * l = a.loc + (size_t) (t*a.n_used + i)*2;
        const uint32_t   r = l[1];
        return (size_t) l[0]*MX_XK + step*(r >> 8) + (r & 255);
    };
    for (int i = lane & 3; i < a.n_used; i += 4) {
        *(uint32_t *) (a.xc + line(i)*64 + (lane & ~3)) = w;
    }
    if (lane < a.n_used) {
        *(float *) (a.xs + line(lane)*4) = d;
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif
}

// A wave runs 64 weight rows, one per lane, against the tokens of a tile, up: four such groups of rows one after another.
// In assembly, as every register is taken and there must be no stack:
//   v[0:7] codes, v[8:9] shifts of the blocks and scale of the row, both of the next step; v[10:13] tables, v[14:15] scratch,
//   v16 target of the prefetches, v17 lane*16, v18 scale of the rows, v[20:35] weights, v[36:63] sums
//   s[0:1] activations and s[2:3] their scales, as if the tile were full; s[4:5] codes, s6 s7 offsets of this step in both,
//   s8 s9 of the next one, s10 pairs left out, s11 their code, s12 s13 which copy, s14 bytes of a step, s15 step, s[16:18] scratch,
//   s19 groups left, s[20:21] s[22:23] where the results go, s24 factor of the scales, s25 number of tokens
//   s[32:63] s[64:95] pairs of tokens in turn, s[28:29] s[30:31] their scales
// The code of a pair takes its loads from where it stands, so the last pairs of the tile are entered by a jump, and there is neither
// a counter nor a check on the way; the sums of the tokens end at v63. A pair loads the next one, the last pair that of the next
// step. Two copies: the pairs of a step begin in the first or in the second buffer.
#define MX_PB 300 // bytes of the code of a pair
#define MX_ASM_LOADS R"(
        s_load_dwordx16 s[32:47], s[0:1], s16
        s_load_dwordx16 s[48:63], s[0:1], s16 offset:64
        s_load_dwordx2 s[28:29], s[2:3], s17
        v_lshrrev_b32_e32 v14, 1, v17
        v_add_u32_e32 v14, %[ks]*2048, v14
        global_load_dwordx2 v[8:9], v14, s[4:5]
        global_load_dwordx4 v[0:3], v17, s[4:5]
        global_load_dwordx4 v[4:7], v17, s[4:5] offset:1024
        global_load_dword v16, v17, s[4:5]
)"
#define MX_ASM_GROUP R"(
    .macro mx_shifted d, a, b
        s_mov_b32 s16, \a
        v_lshlrev_b32_e64 v\d, v14, s16
        v_add_u32_e32 v\d, \b, v\d
    .endm
    // Four codes of sign and three bits -> int8. v_perm_b32 takes a byte of the table for 0..7 and fills with a sign bit, 0 or 255 for
    // 8..15, the tables of both signs are made so that what one fills in is undone in the other by the xor
    .macro mx_block n, w, sh
        v_bfe_u32 v14, v8, \sh, 4
        mx_shifted 10, 0x03020100, 0x000000FF
        mx_shifted 11, 0xF3F7FA04, 0xFFFFFF00
        mx_shifted 12, 0x0301FF00, 0xFF000000
        mx_shifted 13, 0x0C0805FC, 0xFEFF0000
        .irp i, 0, 1, 2, 3
            v_and_b32_e32 v14, 0x0F0F0F0F, v[\n+\i]
            v_perm_b32 v15, v11, v10, v14
            v_xor_b32_e32 v14, 0x08080808, v14
            v_perm_b32 v14, v13, v12, v14
            v_xor_b32_e32 v[\w+\i], v14, v15
            v_lshrrev_b32_e32 v14, 4, v[\n+\i]
            v_and_b32_e32 v14, 0x0F0F0F0F, v14
            v_perm_b32 v15, v11, v10, v14
            v_xor_b32_e32 v14, 0x08080808, v14
            v_perm_b32 v14, v13, v12, v14
            v_xor_b32_e32 v[\w+4+\i], v14, v15
        .endr
    .endm
    .macro mx_pair q, x, y, dx, dy
        s_waitcnt lgkmcnt(0)
        .if (\q) == %[tn]/2-1
            s_load_dwordx16 s[\y:\y+15], s[0:1], s8
            s_load_dwordx16 s[\y+16:\y+31], s[0:1], s8 offset:64
            s_load_dwordx2 s[\dy:\dy+1], s[2:3], s9
        .else
            s_load_dwordx16 s[\y:\y+15], s[0:1], s6 offset:((\q)+1)*128
            s_load_dwordx16 s[\y+16:\y+31], s[0:1], s6 offset:((\q)+1)*128+64
            s_load_dwordx2 s[\dy:\dy+1], s[2:3], s7 offset:((\q)+1)*8
        .endif
        v_dot4_i32_i8 v14, v20, s[\x], 0
        v_dot4_i32_i8 v15, v20, s[\x+16], 0
        .irp i, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
            v_dot4_i32_i8 v14, v[20+\i], s[\x+\i], v14
            v_dot4_i32_i8 v15, v[20+\i], s[\x+16+\i], v15
        .endr
        v_cvt_f32_i32_e32 v14, v14
        v_cvt_f32_i32_e32 v15, v15
        v_fmac_f32_e32 v[36+2*(\q)], s[\dx], v14
        v_fmac_f32_e32 v[37+2*(\q)], s[\dx+1], v15
    .endm

    10: // a group of rows
        s_mov_b32 s15, 0
        s_mov_b32 s6, 0
    .set mx_q, 36
    .rept %[tn]
        v_mov_b32_e32 v[mx_q], 0
        .set mx_q, mx_q+1
    .endr
    2:  // a step: its weights, then the loads of the next ones
        s_and_b32 s17, s15, 3
        s_lshl_b32 s17, s17, 3
        s_waitcnt vmcnt(1) // the last load is a prefetch
        mx_block 0, 20, s17
        s_add_u32 s17, s17, 4
        mx_block 4, 28, s17
        s_add_u32 s15, s15, 1
        s_add_u32 s8, s6, s14
        s_add_u32 s4, s4, 2048
        s_addc_u32 s5, s5, 0
        s_cmp_lg_u32 s15, %[ks]
        s_cbranch_scc1 3f
        s_mov_b32 s15, 0
        s_mov_b32 s8, 0
        s_add_u32 s4, s4, %[gap]
        s_addc_u32 s5, s5, 0
        v_mul_f32_e32 v18, s24, v9
        s_cmp_eq_u32 s19, 0
        s_cbranch_scc1 5f
    3:  s_and_b32 s16, s15, 3
        s_cbranch_scc1 4f
        s_mul_i32 s16, s15, 1920
        s_sub_u32 s16, %[ks]*2048, s16
        v_lshrrev_b32_e32 v14, 1, v17
        v_add_u32_e32 v14, s16, v14
        global_load_dwordx2 v[8:9], v14, s[4:5]
    4:  global_load_dwordx4 v[0:3], v17, s[4:5]
        global_load_dwordx4 v[4:7], v17, s[4:5] offset:1024
        s_add_u32 s16, s8, s14 // the activations after the next step to L2
        s_cmp_eq_u32 s15, %[ks]-1
        s_cselect_b32 s16, s8, s16
        s_lshl_b32 s17, s10, 7
        s_add_u32 s16, s16, s17
        s_sub_u32 s17, s14, 64
        v_lshlrev_b32_e32 v14, 2, v17
        v_min_u32_e32 v14, s17, v14
        v_add_u32_e32 v14, s16, v14
        global_load_dword v16, v14, s[0:1]
    5:  s_lshr_b32 s7, s6, 4
        s_mov_b32 s17, s8
        s_lshl_b32 s16, s10, 7
        s_add_u32 s8, s8, s16
        s_lshr_b32 s9, s8, 4
        s_xor_b32 s12, s12, s13
        s_add_u32 s18, s11, s12
        s_getpc_b64 vcc
    6:  s_add_u32 vcc_lo, vcc_lo, s18
        s_addc_u32 vcc_hi, vcc_hi, 0
        s_add_u32 vcc_lo, vcc_lo, 7f-6b
        s_addc_u32 vcc_hi, vcc_hi, 0
        s_setpc_b64 vcc
    7:
    .set mx_q, 0
    .rept %[tn]/4
        mx_pair mx_q, 32, 64, 28, 30
        mx_pair mx_q+1, 64, 32, 30, 28
        .set mx_q, mx_q+2
    .endr
        s_branch 9f
    8:
    .set mx_q, 0
    .rept %[tn]/4
        mx_pair mx_q, 64, 32, 30, 28
        mx_pair mx_q+1, 32, 64, 28, 30
        .set mx_q, mx_q+2
    .endr
    .if 8b-7b != %[tn]/2*%[pb]+4
        .error "MX_PB"
    .endif
    9:  s_mov_b32 s6, s17
        s_cmp_lg_u32 s15, 0
        s_cbranch_scc1 2b
    .purgem mx_shifted
    .purgem mx_block
    .purgem mx_pair
)"
// Sums of up -> (28*tanh)^2 of them as int8 with one scale, s[20:21] lines of the tokens, s[22:23] their scales. tanh is a fraction of
// polynomials, its factors go to the scale of down. The scale is the maximum plus a bit over 1/128 of it, over 128: the largest value
// becomes 127.0 .. 127.49. v[20:27] scratch, v19 scales, v15 lane
#define MX_ASM_UP R"(
    .macro mx_max op:vararg
        v_max_f32_dpp v21, v21, v21 \op
        v_max_f32_dpp v25, v25, v25 \op
        s_nop 0
    .endm
        v_lshrrev_b32_e32 v15, 4, v17
        v_mov_b32_e32 v19, 0
        s_mov_b32 s16, 0x409F0A3D // 4.97
    .set mx_q, %[tn]/2-1
    .rept %[tn]/2
        .irp h, 0, 1
            .set mx_a, 36+2*mx_q+\h
            .set mx_t, 20+4*\h
            v_mul_f32_e32 v[mx_a], v18, v[mx_a]
            v_med3_f32 v[mx_a], v[mx_a], 0, s16
            v_mul_f32_e32 v[mx_t], v[mx_a], v[mx_a]
            v_add_f32_e32 v[mx_t+1], 0x43BD0000, v[mx_t] // 378
            v_add_f32_e32 v[mx_t+2], 0x42E10000, v[mx_t] // 112.5
            v_madak_f32 v[mx_t+1], v[mx_t+1], v[mx_t], 0x46875A00 // 17325
            v_madak_f32 v[mx_t+2], v[mx_t+2], v[mx_t], 0x450B3800 // 2227.5
            v_madak_f32 v[mx_t+1], v[mx_t+1], v[mx_t], 0x4803F7C0 // 135135
            v_madak_f32 v[mx_t+2], v[mx_t+2], v[mx_t], 0x4596D200 // 4826.25
            v_mul_f32_e32 v[mx_a], v[mx_a], v[mx_t+1]
            v_rcp_f32_e32 v[mx_t+2], v[mx_t+2]
            v_mul_f32_e32 v[mx_a], v[mx_a], v[mx_t+2]
            v_mul_f32_e32 v[mx_a], v[mx_a], v[mx_a]
        .endr
        .set mx_a, 36+2*mx_q
        s_nop 1
        v_max_f32_dpp v21, v[mx_a], v[mx_a] quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_max_f32_dpp v25, v[mx_a+1], v[mx_a+1] quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        s_nop 0
        mx_max quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        mx_max row_ror:4 row_mask:0xf bank_mask:0xf
        mx_max row_ror:8 row_mask:0xf bank_mask:0xf
        mx_max row_bcast:15 row_mask:0xa bank_mask:0xf
        mx_max row_bcast:31 row_mask:0xc bank_mask:0xf
        v_readlane_b32 s17, v21, 63
        v_readlane_b32 s18, v25, 63
        s_max_u32 s17, s17, 0x0D000000
        s_max_u32 s18, s18, 0x0D000000
        s_add_u32 s17, s17, 0xFC810400
        s_add_u32 s18, s18, 0xFC810400
        v_rcp_f32_e32 v21, s17
        v_rcp_f32_e32 v25, s18
        v_writelane_b32 v19, s17, 2*mx_q
        v_writelane_b32 v19, s18, 2*mx_q+1
        v_mul_f32_e32 v[mx_a], v[mx_a], v21
        v_mul_f32_e32 v[mx_a+1], v[mx_a+1], v25
        v_cvt_rpi_i32_f32_e32 v[mx_a], v[mx_a]
        v_cvt_rpi_i32_f32_e32 v[mx_a+1], v[mx_a+1]
        global_store_byte v15, v[mx_a], s[20:21] offset:mx_q*128
        global_store_byte v15, v[mx_a+1], s[20:21] offset:mx_q*128+64
        .if mx_q != 0
            s_cmp_eq_u32 s10, mx_q
            s_cbranch_scc1 1f
            .set mx_q, mx_q-1
        .endif
    .endr
    1:  // the scales of the tokens that are there
        s_lshl_b32 s16, s10, 1
        s_sub_u32 s17, %[tn], s16
        s_bfm_b64 exec, s17, s16
        v_lshrrev_b32_e32 v14, 2, v17
        global_store_dword v14, v19, s[22:23]
        s_mov_b64 exec, -1
        // the next group
        s_add_u32 s20, s20, s14
        s_addc_u32 s21, s21, 0
        s_lshr_b32 s16, s14, 4
        s_add_u32 s22, s22, s16
        s_addc_u32 s23, s23, 0
        s_sub_u32 s19, s19, 1
        s_cbranch_scc0 10b
    .purgem mx_max
)"
// Sums of down times their scale to the places of the tokens: s[20:21] result, s[22:23] numbers of the places, v15 bytes of the row
#define MX_ASM_DOWN R"(
        s_waitcnt lgkmcnt(0) // the last pair has loaded there
        s_load_dwordx16 s[32:47], s[22:23], 0
        s_load_dwordx16 s[48:63], s[22:23], 64
        s_waitcnt lgkmcnt(0)
        v_lshrrev_b32_e32 v15, 2, v17
    .set mx_q, %[tn]-1
        s_bitcmp1_b32 s25, 0
        s_cbranch_scc1 2f // the last one of an odd number is not there
    .rept %[tn]/2
        s_mul_i32 s16, s[32+mx_q], 3072
        v_mul_f32_e32 v[36+mx_q], v18, v[36+mx_q]
        v_add_u32_e32 v14, s16, v15
        global_store_dword v14, v[36+mx_q], s[20:21]
        .if mx_q == %[tn]-1
    2:
        .endif
        .set mx_q, mx_q-1
        s_mul_i32 s16, s[32+mx_q], 3072
        v_mul_f32_e32 v[36+mx_q], v18, v[36+mx_q]
        v_add_u32_e32 v14, s16, v15
        global_store_dword v14, v[36+mx_q], s[20:21]
        .if mx_q != 0
            s_cmp_eq_u32 s10, mx_q/2
            s_cbranch_scc1 1f
            .set mx_q, mx_q-1
        .endif
    .endr
    1:
)"

#define MX_ASM_REGS \
        "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v18", "v19", "v20", "v21", \
        "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40", "v41", \
        "v42", "v43", "v44", "v45", "v46", "v47", "v48", "v49", "v50", "v51", "v52", "v53", "v54", "v55", "v56", "v57", "v58", "v59", "v60", "v61", \
        "v62", "v63", \
        "s6", "s7", "s8", "s9", "s15", "s18", "s28", "s29", "s30", "s31", "s32", "s33", "s34", "s35", "s36", "s37", "s38", "s39", "s40", "s41", \
        "s42", "s43", "s44", "s45", "s46", "s47", "s48", "s49", "s50", "s51", "s52", "s53", "s54", "s55", "s56", "s57", "s58", "s59", "s60", "s61", \
        "s62", "s63", "s64", "s65", "s66", "s67", "s68", "s69", "s70", "s71", "s72", "s73", "s74", "s75", "s76", "s77", "s78", "s79", "s80", "s81", \
        "s82", "s83", "s84", "s85", "s86", "s87", "s88", "s89", "s90", "s91", "s92", "s93", "s94", "s95", \
        "vcc", "scc"

template <bool DOWN>
static __global__ void __attribute__((amdgpu_num_vgpr(64))) __launch_bounds__(128) mx_gemm(const ggml_cuda_moe4_args a, const float factor) { // of the scales of the rows
#if defined(GGML_USE_HIP) && defined(GCN)
    static_assert(M4_TN == 28 && MX_NE*4 == 3072, "the assembly");
    constexpr int KS = DOWN ? MX_QK : MX_XK, NR = DOWN ? 1 : 4, NG = (DOWN ? MX_NE : MX_FF)/64/NR/2;
    constexpr size_t GB = mx_group(DOWN ? MX_FF : MX_NE);
    const uint32_t p = blockIdx.x/NG;
    if (p >= moe_sload<uint32_t>((moe_sptr) a.n_tiles)) {
        return;
    }
    const moe_i4   tile = moe_sload<moe_i4>((moe_sptr) (a.tiles + p));
    const uint32_t place = tile.x, first = tile.y, count = tile.z, store = tile.w;
    const uint32_t even = (count + 1) & ~1u, skip = min(M4_TN/2 - even/2, M4_TN/2 - 1u); // never a jump out of the code
    const uint32_t g    = (blockIdx.x%NG*2 + __builtin_amdgcn_readfirstlane(threadIdx.x >> 6))*NR;
    const char * x = (DOWN ? a.qc : a.xc) + (size_t) store*(KS*64) - (size_t) (skip*128);
    const char * d = (DOWN ? a.qs : a.xs) + (size_t) store*(KS*4)  - (size_t) (skip*8);
    const uint8_t * w = (DOWN ? a.wd : a.wu) + place*(DOWN ? MX_SD : MX_SU) + g*GB;
    // as if the tile were full
    const size_t line = (size_t) store*MX_QK + g*even;
    const char * o0 = DOWN ? (const char *) a.out + g*256 : a.qc + line*64 - (size_t) (skip*128);
    const char * o1 = DOWN ? (const char *) (a.order + first) - (size_t) (skip*8) : a.qs + line*4 - (size_t) (skip*8);
#define MX_ASM_ARGS "{s[0:1]}"(x), "{s[2:3]}"(d), "{s[4:5]}"(w), "{s10}"(skip), "{s11}"(skip*MX_PB), "{s12}"(0), "{s13}"(skip & 1 ? M4_TN/2*MX_PB + 4 : 0), \
        "{s14}"(even*64), "{s16}"(skip*128), "{s17}"(skip*8), "{s19}"(NR - 1), "{s[20:21]}"(o0), "{s[22:23]}"(o1), "{s24}"(factor), \
        "{s25}"(count), "{v17}"((threadIdx.x & 63)*16), [ks] "i"(KS), [gap] "i"(GB - KS*2048), [tn] "i"(M4_TN), [pb] "i"(MX_PB)
    if constexpr (DOWN) {
        asm volatile(MX_ASM_LOADS MX_ASM_GROUP MX_ASM_DOWN "s_endpgm" :: MX_ASM_ARGS : MX_ASM_REGS);
    } else {
        asm volatile(MX_ASM_LOADS MX_ASM_GROUP MX_ASM_UP "s_endpgm" :: MX_ASM_ARGS : MX_ASM_REGS);
    }
    __builtin_unreachable();
#else
    GGML_UNUSED(a); GGML_UNUSED(factor);
    NO_DEVICE_CODE;
#endif
}

size_t ggml_cuda_mx_scratch(const int64_t n) {
    const int64_t nt = moe4_max_tiles(n), ns = n + nt + 8; // the streams read a few lines past the last tile
    return (size_t) ns*(MX_XK + MX_QK)*68 + 4*256 + GGML_PAD(nt*sizeof(moe4_tile), 256) + GGML_PAD(n*sizeof(uint32_t), 256) + GGML_PAD(n*2*sizeof(uint32_t), 256);
}

static ggml_cuda_moe4_args mx_place(ggml_cuda_moe4_args a, void * scratch) {
    const int64_t n = (int64_t) a.T*a.n_used, nt = moe4_max_tiles(n), ns = n + nt + 8;
    char * p = (char *) scratch;
    auto place = [&](const size_t size) { char * r = p; p += GGML_PAD(size, 256); return r; };
    a.n_tiles = (uint32_t *)  place(4);
    a.tiles   = (moe4_tile *) place(nt*sizeof(moe4_tile));
    a.order   = (uint32_t *)  place(n*sizeof(uint32_t));
    a.loc     = (uint32_t *)  place(n*2*sizeof(uint32_t));
    a.xc      = place((size_t) ns*MX_XK*64);
    a.qc      = place((size_t) ns*MX_QK*64);
    a.xs      = place((size_t) ns*MX_XK*4);
    a.qs      = p;
    return a;
}

static void mx_ffn(const ggml_cuda_moe4_args & args, void * scratch, const float limit, cudaStream_t stream) {
    const ggml_cuda_moe4_args a = mx_place(args, scratch);
    const int64_t n = (int64_t) a.T*a.n_used, nt = std::min(n, moe4_max_tiles(n));
    moe4_route<<<1, M4_NEXP, 0, stream>>>(a);
    mx_scatter<<<dim3(a.T, MX_XK/4), 256, 0, stream>>>(a);
    mx_gemm<false><<<nt*(MX_FF/512), 128, 0, stream>>>(a, 1.0f/limit);
    mx_gemm<true><<<nt*(MX_NE/128), 128, 0, stream>>>(a, (limit/28.0f)*(limit/28.0f)); // 28: see MX_ASM_UP
    CUDA_CHECK(cudaGetLastError());
}

#ifndef MX_BENCH
// MUL_MAT_ID (up) -> SCALE, TANH, SCALE, RELU, SQR -> MUL_MAT_ID (down)
int ggml_cuda_try_mx_ffn(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
#if defined(GGML_USE_HIP)
    const ggml_tensor * up = cgraph->nodes[i], * w = up->src[0];
    if (w->type != GGML_TYPE_MXFP4 || w->buffer == nullptr || !ggml_backend_buft_is_cuda_repack(w->buffer->buft)) {
        return 0;
    }
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SQR, GGML_OP_MUL_MAT_ID };
    const int out = i + 6;
    // other kernels do not know this layout, so there is no way back
    GGML_ASSERT(w->ne[0] == MX_NE && w->ne[2] == MX_NEXP && i + 6 < cgraph->n_nodes && ggml_can_fuse_subgraph(cgraph, i, 7, ops, &out, 1));
    const ggml_tensor * const * t = cgraph->nodes + i;
    const ggml_tensor * down = t[6], * x = up->src[1], * ids = up->src[2];
    for (int k = 1; k < 6; k++) {
        GGML_ASSERT(t[k]->src[0] == t[k - 1]);
    }
    const float limit = ggml_get_op_params_f32(t[3], 0);
    GGML_ASSERT(down->src[1] == t[5] && down->src[2] == ids && up->src[3] == nullptr && down->src[3] == nullptr);
    GGML_ASSERT(ggml_get_unary_op(t[2]) == GGML_UNARY_OP_TANH && ggml_get_unary_op(t[4]) == GGML_UNARY_OP_RELU);
    GGML_ASSERT(limit > 0.0f && ggml_get_op_params_f32(t[1], 1) == 0.0f && ggml_get_op_params_f32(t[3], 1) == 0.0f && fabsf(limit*ggml_get_op_params_f32(t[1], 0) - 1.0f) < 1e-5f);
    const int64_t T = ids->ne[1], U = ids->ne[0];
    GGML_ASSERT(down->src[0]->type == GGML_TYPE_MXFP4 && down->src[0]->ne[0] == MX_FF && down->src[0]->ne[2] == MX_NEXP && ggml_backend_buft_is_cuda_repack(down->src[0]->buffer->buft));
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[1] == 1 && x->ne[2] == T && x->ne[3] == 1 && x->nb[0] == sizeof(float));
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t) && U <= 64 && T*U <= (1 << 20) && down->type == GGML_TYPE_F32 && ggml_is_contiguous(down));
    ggml_cuda_moe4_args a = {};
    a.x      = (const float *) x->data;
    a.s1     = x->nb[2]/sizeof(float);
    a.ids    = (const int32_t *) ids->data;
    a.si1    = ids->nb[1]/sizeof(int32_t);
    a.n_used = U;
    a.T      = T;
    a.wu     = (const uint8_t *) w->data;
    a.wd     = (const uint8_t *) down->src[0]->data;
    a.out    = (float *) down->data; // may lie over x or ids: both are read before the first write
    ggml_cuda_pool_alloc<char> scratch(ctx.pool());
    char * p = scratch.alloc(ggml_cuda_mx_scratch(T*U) + 256);
    mx_ffn(a, (void *) GGML_PAD((uintptr_t) p, 256), limit, ctx.stream());
    return 7;
#else
    GGML_UNUSED(ctx); GGML_UNUSED(cgraph); GGML_UNUSED(i);
    return 0;
#endif
}
#endif
