#pragma once
// Layout of the low-bit experts of deepseek41, shared by the cards (gcn-iq.cu) and the CPU
#include "ggml.h"
#include <cstdint>
#include <cstring>
#include <initializer_list>

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP__)
#define IQ_HD __host__ __device__ __forceinline__
#else
#define IQ_HD inline
#endif

// The experts have a layout of their own, the CPU reads the same bytes. It has the size of the GGUF one.
// An expert is 9 shares of 256 hidden units, which are computed apart from each other. A share: 256 rows of gate, 256 rows of up,
// the 256 columns of down. A row of gate or up is K/32 groups, field after field, then the fp16 factors of 256 weights. The columns of down: field after
// field for all 5120 rows, then their factors.
//   IQ1_S    a: 4 x idx8              b: u16 with 4 x 3 idx bits, 3 scale, 1 shift
//   IQ2_XXS  a: 4 x idx8, 4 x 7 signs, 4 scale
//   IQ2_XS   a: 4 x (9 idx, 7 signs)  b: 2 x 4 scale
//   IQ2_S    a: 4 x idx8, 4 x 8 signs b: 4 x 2 idx bits  c: 2 x 4 scale
//   IQ3_XXS  a: 8 x idx8              b: 4 x 7 signs, 4 scale
//   Q2_K     a: 2 words of 16 weights, bits 2k of byte i: weight 4k + i  b: 2 x (4 scale, 4 minimum)  factors: scale, minimum
enum iq_type { IQ_1S, IQ_2XXS, IQ_2XS, IQ_2S, IQ_3XXS, IQ_2K, IQ_N };

struct iq_fmt { int a, b, c, d; }; // bytes of the fields for 32 weights, of the factors for 256
static constexpr IQ_HD iq_fmt iq_format(const int t) {
    return t == IQ_1S ? iq_fmt {4, 2, 0, 2} : t == IQ_2XXS ? iq_fmt {8, 0, 0, 2} : t == IQ_2XS ? iq_fmt {8, 1, 0, 2} :
           t == IQ_2S ? iq_fmt {8, 1, 1, 2} : t == IQ_3XXS ? iq_fmt {8, 4, 0, 2} : iq_fmt {8, 2, 0, 4};
}
#define IQ_NE   5120
#define IQ_FF   2304
#define IQ_NEXP 384
#define IQ_USED 6
#define IQ_SH   (IQ_FF/256) // shares of an expert
#define IQ_SIDES 2          // in host memory: the first shares of an expert are in one memory node, the others in the second one
#define IQ_TN   64          // tokens of a tile
#define IQ_XK   (IQ_NE/64)  // steps of 64 values
#define IQ_QK   (IQ_FF/64)

static constexpr IQ_HD int iq_first(const int e, const int side) { return side == 0 ? 0 : side == 1 ? 4 + (e & 1) : IQ_SH; } // share, on a side up to that of the next side

static constexpr IQ_HD uint32_t iq_row(const int t) { // of gate and up
    const iq_fmt f = iq_format(t);
    return IQ_NE/32*(f.a + f.b + f.c) + IQ_NE/256*f.d;
}
static constexpr IQ_HD uint32_t iq_cols(const int t) { // of down, in a share
    const iq_fmt f = iq_format(t);
    return IQ_NE*(8*(f.a + f.b + f.c) + f.d);
}
static constexpr IQ_HD uint32_t iq_share(const int gu, const int d) { return 512*iq_row(gu) + iq_cols(d); }

static inline int iq_type_of(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return IQ_1S;
        case GGML_TYPE_IQ2_XXS: return IQ_2XXS;
        case GGML_TYPE_IQ2_XS:  return IQ_2XS;
        case GGML_TYPE_IQ2_S:   return IQ_2S;
        case GGML_TYPE_IQ3_XXS: return IQ_3XXS;
        case GGML_TYPE_Q2_K:    return IQ_2K;
        default:                return -1;
    }
}

// 256 weights
static inline void iq_pack_block(const int t, const uint8_t * s, uint8_t * a, uint8_t * b, uint8_t * c, uint8_t * d) {
    const uint8_t * q = s + 2;
    memcpy(d, s, 2);
    switch (t) {
        case IQ_1S:   memcpy(a, q, 32); memcpy(b, q + 32, 16); break;
        case IQ_2XXS: memcpy(a, q, 64); break;
        case IQ_2XS:  memcpy(a, q, 64); memcpy(b, q + 64, 8); break;
        case IQ_2S:
            for (int g = 0; g < 8; g++) {
                memcpy(a + 8*g, q + 4*g, 4);
                memcpy(a + 8*g + 4, q + 32 + 4*g, 4);
            }
            memcpy(b, q + 64, 8);
            memcpy(c, q + 72, 8);
            break;
        case IQ_3XXS: memcpy(a, q, 64); memcpy(b, q + 64, 32); break;
        case IQ_2K: // scales, weights, d, dmin
            memcpy(b, s, 16);
            for (int i = 0; i < 2; i++) { // 128 weights: bits 2k of a byte are the weights 32k + byte
                for (int k = 0; k < 4; k++) {
                    for (int h = 0; h < 2; h++) { // 16 weights
                        uint32_t v = 0;
                        for (int w = 0; w < 16; w++) {
                            v |= (uint32_t) ((s[16 + i*32 + h*16 + w] >> (2*k)) & 3) << (8*(w%4) + w/4*2);
                        }
                        memcpy(a + (i*8 + k*2 + h)*4, &v, 4);
                    }
                }
            }
            memcpy(d, s + 80, 4);
            break;
    }
}

// an expert from the GGUF layout
static inline void iq_pack(const ggml_type gu, const ggml_type d, const void * gate, const void * up, const void * down, void * dst) {
    const int tg = iq_type_of(gu), td = iq_type_of(d);
    GGML_ASSERT(tg >= 0 && td >= 0);
    const iq_fmt f = iq_format(tg), h = iq_format(td);
    const size_t rs = iq_row(tg), bg = ggml_type_size(gu), bd = ggml_type_size(d), G = IQ_NE/32;
    for (int sh = 0; sh < IQ_SH; sh++) {
        uint8_t * o = (uint8_t *) dst + (size_t) sh*iq_share(tg, td);
        for (const void * m : { gate, up }) {
            const uint8_t * s = (const uint8_t *) m + (size_t) sh*256*(IQ_NE/256)*bg;
            for (int r = 0; r < 256; r++, o += rs) {
                uint8_t * b = o + G*f.a, * c = b + G*f.b, * e = c + G*f.c;
                for (int i = 0; i < IQ_NE/256; i++, s += bg) {
                    iq_pack_block(tg, s, o + i*8*f.a, b + i*8*f.b, c + i*8*f.c, e + i*f.d);
                }
            }
        }
        uint8_t * b = o + IQ_NE*8*h.a, * c = b + IQ_NE*8*h.b, * e = c + IQ_NE*8*h.c;
        for (int r = 0; r < IQ_NE; r++) {
            iq_pack_block(td, (const uint8_t *) down + ((size_t) r*IQ_SH + sh)*bd, o + r*8*h.a, b + r*8*h.b, c + r*8*h.c, e + r*h.d);
        }
    }
}

