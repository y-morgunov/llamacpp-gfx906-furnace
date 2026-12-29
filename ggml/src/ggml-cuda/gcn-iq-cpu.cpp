#include "gcn-iq-cpu.h"
#include <cmath>
#include <algorithm>
#define GGML_COMMON_IMPL_CPP
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

iqk_tab iqk_t;
void iqk_init() {
    static bool ready = false;
    if (ready) {
        return;
    }
    ready = true;
    memcpy(iqk_t.g2xxs, iq2xxs_grid, sizeof(iq2xxs_grid));
    memcpy(iqk_t.g2xs,  iq2xs_grid,  sizeof(iq2xs_grid));
    memcpy(iqk_t.g2s,   iq2s_grid,   sizeof(iq2s_grid));
    memcpy(iqk_t.g3xxs, iq3xxs_grid, sizeof(iq3xxs_grid));
    for (int i = 0; i < 2048; i++) {
        uint8_t b[8]; memcpy(b, &iq1s_grid[i], 8);
        for (auto & v : b) v = (uint8_t) (v + 1);
        memcpy(&iqk_t.g1s[i], b, 8);
    }
    for (int i = 0; i < 256; i++) for (int j = 0; j < 16; j++) {
        if (i < 16) iqk_t.sc[i][j] = 2*i + 1;
        iqk_t.sc2[i][j] = 2*(j < 8 ? i & 15 : i >> 4) + 1;
    }
}

IQK void iqk_quant(const float * v, int K, iqk_vec & x) {
    const __m256 sg = _mm256_set1_ps(-0.0f);
    for (int b = 0; b < K/256; b++, v += 256) {
        __m256 m = _mm256_setzero_ps();
        for (int i = 0; i < 256; i += 8) m = _mm256_max_ps(m, _mm256_andnot_ps(sg, _mm256_loadu_ps(v + i)));
        alignas(32) float t[8]; _mm256_store_ps(t, m);
        const float mx = *std::max_element(t, t + 8);
        x.d[b] = mx/127.0f;
        const __m256 inv = _mm256_set1_ps(mx > 0 ? 127.0f/mx : 0.0f);
        for (int g = 0; g < 8; g++) {
            __m256i i[4];
            for (int k = 0; k < 4; k++) i[k] = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(v + 32*g + 8*k), inv));
            const __m256i q = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(_mm256_packs_epi32(i[0], i[1]), _mm256_packs_epi32(i[2], i[3])), _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
            _mm256_store_si256((__m256i *) (x.q + 256*b + 32*g), q);
            const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1), q), _mm256_set1_epi16(1));
            const __m128i h = _mm_hadd_epi32(_mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1)), _mm_setzero_si128());
            x.s32[8*b + g] = _mm_cvtsi128_si32(_mm_hadd_epi32(h, h));
        }
    }
}

IQKI __m256i quad(const uint64_t * g, size_t a, size_t b, size_t c, size_t d) {
    const __m128i l = _mm_castps_si128(_mm_loadh_pi(_mm_castsi128_ps(_mm_loadl_epi64((const __m128i *) (g + a))), (const __m64 *) (g + b)));
    const __m128i h = _mm_castps_si128(_mm_loadh_pi(_mm_castsi128_ps(_mm_loadl_epi64((const __m128i *) (g + c))), (const __m64 *) (g + d)));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(l), h, 1);
}
// 8 x 7 bits -> bytes with the eighth bit so that the parity is even
IQKI uint64_t even(uint64_t s56) {
    const uint64_t t = _pdep_u64(s56, 0x7f7f7f7f7f7f7f7full);
    const uint64_t p = _mm_cvtsi128_si64(_mm_clmulepi64_si128(_mm_cvtsi64_si128(t), _mm_set1_epi8(-1), 0)); // xor of all lower bits
    return t | ((p ^ (p << 8)) & 0x8080808080808080ull);
}
struct sgn_c { __m256i idx, bit; };
IQKI sgn_c sgn_k() {
    return { _mm256_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3), _mm256_set1_epi64x(0x8040201008040201ll) };
}
IQKI __m256i flip(__m256i bits, const int8_t * x, const sgn_c & k) { // bits: 32 signs in every dword
    const __m256i m = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(bits, k.idx), k.bit), k.bit);
    return _mm256_sub_epi8(_mm256_xor_si256(m, _mm256_load_si256((const __m256i *) x)), m);
}
IQKI float hsum(__m256 a) {
    __m128 b = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    b = _mm_add_ps(b, _mm_movehl_ps(b, b));
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_movehdup_ps(b)));
}
IQKI uint64_t u64(const uint8_t * p) { uint64_t v; memcpy(&v, p, 8); return v; }
IQKI uint32_t u32(const uint8_t * p) { uint32_t v; memcpy(&v, p, 4); return v; }

// COLS: the 256 columns of a share, y += scale*product, else rows of gate or up
template <int T, bool COLS> IQK static void rows(const uint8_t * w, int r0, int n, const iqk_vec & x, float * y, float scale) {
    constexpr iq_fmt F = iq_format(T);
    constexpr int K = COLS ? 256 : IQ_NE, G = K/32;
    const sgn_c k = sgn_k();
    const float fs = (T == IQ_3XXS ? 0.25f : 0.125f)*scale;
    const uint8_t * A = w + (size_t) r0*8*F.a, * B = w + (size_t) IQ_NE*8*F.a + (size_t) r0*8*F.b, * C = w + (size_t) IQ_NE*8*(F.a + F.b) + (size_t) r0*8*F.c, * D = w + (size_t) IQ_NE*8*(F.a + F.b + F.c) + (size_t) r0*2;
    for (int r = 0; r < n; r++) {
        if constexpr (!COLS) {
            A = w + (size_t) (r0 + r)*iq_row(T); B = A + G*F.a; C = B + G*F.b; D = C + G*F.c;
        }
        __m256 acc = _mm256_setzero_ps();
        for (int b = 0; b < K/256; b++) {
            __m256i s = _mm256_setzero_si256();
            const int8_t * q = x.q + 256*b;
            for (int g = 0; g < 8; g += 2, A += 2*F.a, B += 2*F.b, C += 2*F.c, q += 64) {
                __m256i g0, g1, v0, v1;
                if constexpr (T == IQ_2XXS || T == IQ_3XXS) {
                    const uint64_t sg = T == IQ_2XXS ? (uint64_t) u32(A + 4) | (uint64_t) u32(A + 12) << 32 : u64(B);
                    alignas(16) uint32_t e[2]; const uint64_t ev = even(_pext_u64(sg, 0x0fffffff0fffffffull)); memcpy(e, &ev, 8);
                    if constexpr (T == IQ_2XXS) {
                        g0 = quad(iqk_t.g2xxs, A[0], A[1], A[2],  A[3]);
                        g1 = quad(iqk_t.g2xxs, A[8], A[9], A[10], A[11]);
                    } else {
                        const auto oct = [&](const uint8_t * p) IQK __attribute__((always_inline)) {
                            const __m128i l = _mm_insert_epi32(_mm_insert_epi32(_mm_insert_epi32(_mm_cvtsi32_si128(iqk_t.g3xxs[p[0]]), iqk_t.g3xxs[p[1]], 1), iqk_t.g3xxs[p[2]], 2), iqk_t.g3xxs[p[3]], 3);
                            const __m128i h = _mm_insert_epi32(_mm_insert_epi32(_mm_insert_epi32(_mm_cvtsi32_si128(iqk_t.g3xxs[p[4]]), iqk_t.g3xxs[p[5]], 1), iqk_t.g3xxs[p[6]], 2), iqk_t.g3xxs[p[7]], 3);
                            return _mm256_inserti128_si256(_mm256_castsi128_si256(l), h, 1);
                        };
                        g0 = oct(A); g1 = oct(A + 8);
                    }
                    v0 = _mm256_madd_epi16(_mm256_maddubs_epi16(g0, flip(_mm256_set1_epi32(e[0]), q, k)),      *(const __m256i *) iqk_t.sc[sg >> 28 & 15]);
                    v1 = _mm256_madd_epi16(_mm256_maddubs_epi16(g1, flip(_mm256_set1_epi32(e[1]), q + 32, k)), *(const __m256i *) iqk_t.sc[sg >> 60]);
                } else if constexpr (T == IQ_2XS) {
                    const uint64_t a = u64(A), c = u64(A + 8);
                    const uint64_t ev = even(_pext_u64(a, 0xfe00fe00fe00fe00ull) | _pext_u64(c, 0xfe00fe00fe00fe00ull) << 28);
                    alignas(16) uint32_t e[2]; memcpy(e, &ev, 8);
                    g0 = quad(iqk_t.g2xs, a & 511, a >> 16 & 511, a >> 32 & 511, a >> 48 & 511);
                    g1 = quad(iqk_t.g2xs, c & 511, c >> 16 & 511, c >> 32 & 511, c >> 48 & 511);
                    v0 = _mm256_madd_epi16(_mm256_maddubs_epi16(g0, flip(_mm256_set1_epi32(e[0]), q, k)),      *(const __m256i *) iqk_t.sc2[B[0]]);
                    v1 = _mm256_madd_epi16(_mm256_maddubs_epi16(g1, flip(_mm256_set1_epi32(e[1]), q + 32, k)), *(const __m256i *) iqk_t.sc2[B[1]]);
                } else if constexpr (T == IQ_2S) {
                    const uint32_t h0 = B[0], h1 = B[1];
                    g0 = quad(iqk_t.g2s, A[0] | (h0 << 8 & 0x300), A[1] | (h0 << 6 & 0x300), A[2]  | (h0 << 4 & 0x300), A[3]  | (h0 << 2 & 0x300));
                    g1 = quad(iqk_t.g2s, A[8] | (h1 << 8 & 0x300), A[9] | (h1 << 6 & 0x300), A[10] | (h1 << 4 & 0x300), A[11] | (h1 << 2 & 0x300));
                    v0 = _mm256_madd_epi16(_mm256_maddubs_epi16(g0, flip(_mm256_castps_si256(_mm256_broadcast_ss((const float *) (A + 4))),  q, k)),      *(const __m256i *) iqk_t.sc2[C[0]]);
                    v1 = _mm256_madd_epi16(_mm256_maddubs_epi16(g1, flip(_mm256_castps_si256(_mm256_broadcast_ss((const float *) (A + 12))), q + 32, k)), *(const __m256i *) iqk_t.sc2[C[1]]);
                } else {
                    const uint32_t h0 = B[0] | B[1] << 8, h1 = B[2] | B[3] << 8;
                    g0 = quad(iqk_t.g1s, A[0] | (h0 << 8 & 0x700), A[1] | (h0 << 5 & 0x700), A[2] | (h0 << 2 & 0x700), A[3] | (h0 >> 1 & 0x700));
                    g1 = quad(iqk_t.g1s, A[4] | (h1 << 8 & 0x700), A[5] | (h1 << 5 & 0x700), A[6] | (h1 << 2 & 0x700), A[7] | (h1 >> 1 & 0x700));
                    v0 = _mm256_madd_epi16(_mm256_maddubs_epi16(g0, *(const __m256i *) q),        *(const __m256i *) iqk_t.sc[h0 >> 12 & 7]);
                    v1 = _mm256_madd_epi16(_mm256_maddubs_epi16(g1, *(const __m256i *) (q + 32)), *(const __m256i *) iqk_t.sc[h1 >> 12 & 7]);
                }
                s = _mm256_add_epi32(s, _mm256_add_epi32(v0, v1));
            }
            if constexpr (T == IQ_1S) { // (2s + 1)*(8*dot(g + 1) + (+-1 - 8)*sum)
                const __m256i h  = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *) (B - 16)));
                const __m256i sc = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(h, 11), _mm256_set1_epi32(14)), _mm256_set1_epi32(1));
                const __m256i dl = _mm256_sub_epi32(_mm256_set1_epi32(-7), _mm256_slli_epi32(_mm256_srli_epi32(h, 15), 1));
                s = _mm256_add_epi32(_mm256_slli_epi32(s, 3), _mm256_mullo_epi32(_mm256_mullo_epi32(sc, dl), _mm256_load_si256((const __m256i *) (x.s32 + 8*b))));
            }
            uint16_t d; memcpy(&d, D + 2*b, 2);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_set1_ps(_cvtsh_ss(d)*x.d[b]), acc);
        }
        if constexpr (COLS) {
            y[r0 + r] += hsum(acc)*fs;
            D += 2;
        } else {
            y[r] = hsum(acc)*fs;
        }
    }
}

// Q2_K: 256 columns, weight*scale - minimum for 16 of them
IQK static void cols_2k(const uint8_t * w, int r0, int n, const iqk_vec & x, float * y, float scale) {
    constexpr iq_fmt F = iq_format(IQ_2K);
    const uint8_t * A = w + (size_t) r0*8*F.a, * B = w + (size_t) IQ_NE*8*F.a + (size_t) r0*8*F.b, * D = w + (size_t) IQ_NE*8*(F.a + F.b) + (size_t) r0*F.d;
    const __m256i one8 = _mm256_set1_epi8(1), one16 = _mm256_set1_epi16(1), three = _mm256_set1_epi8(3), sh = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    alignas(32) int16_t sum[16];
    for (int g = 0; g < 16; g += 2) {
        const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(one8, _mm256_load_si256((const __m256i *) (x.q + 16*g))), one16);
        const __m128i l = _mm256_castsi256_si128(p), h = _mm256_extracti128_si256(p, 1), s = _mm_hadd_epi32(l, h), t = _mm_hadd_epi32(s, s);
        sum[g]     = (int16_t) _mm_cvtsi128_si32(t);
        sum[g + 1] = (int16_t) _mm_extract_epi32(t, 1);
    }
    const __m256i sm = _mm256_load_si256((const __m256i *) sum);
    const float f = x.d[0]*scale;
    for (int r = 0; r < n; r++, A += 8*F.a, B += 8*F.b, D += F.d) {
        const __m128i b  = _mm_loadu_si128((const __m128i *) B), m4 = _mm_set1_epi8(15);
        const __m256i sc = _mm256_cvtepu8_epi16(_mm_and_si128(b, m4)), mn = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(b, 4), m4));
        alignas(32) int16_t k[16];
        _mm256_store_si256((__m256i *) k, sc);
        __m256i acc = _mm256_setzero_si256();
        for (int g = 0; g < 8; g++) {
            const __m256i v = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set_m128i(_mm_set1_epi32((int) u32(A + 8*g + 4)), _mm_set1_epi32((int) u32(A + 8*g))), sh), three);
            const __m256i s = _mm256_set_m128i(_mm_set1_epi16(k[2*g + 1]), _mm_set1_epi16(k[2*g]));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(v, _mm256_load_si256((const __m256i *) (x.q + 32*g))), s));
        }
        uint16_t d[2];
        memcpy(d, D, 4);
        const __m256 a = _mm256_fmsub_ps(_mm256_cvtepi32_ps(acc), _mm256_set1_ps(_cvtsh_ss(d[0])), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(mn, sm)), _mm256_set1_ps(_cvtsh_ss(d[1]))));
        y[r0 + r] += hsum(a)*f;
    }
}

#define IQK_CASES(COLS, ...) switch (t) { \
        case IQ_1S:   return rows<IQ_1S,   COLS>(__VA_ARGS__); \
        case IQ_2XXS: return rows<IQ_2XXS, COLS>(__VA_ARGS__); \
        case IQ_2XS:  return rows<IQ_2XS,  COLS>(__VA_ARGS__); \
        case IQ_2S:   return rows<IQ_2S,   COLS>(__VA_ARGS__); \
        case IQ_3XXS: return rows<IQ_3XXS, COLS>(__VA_ARGS__); }
IQK void iqk_rows(int t, const uint8_t * w, int r0, int n, const iqk_vec & x, float * y) { IQK_CASES(false, w, r0, n, x, y, 1.0f) }
IQK void iqk_cols(int t, const uint8_t * w, int r0, int n, const iqk_vec & x, float * y, float scale) {
    if (t == IQ_2K) {
        return cols_2k(w, r0, n, x, y, scale);
    }
    IQK_CASES(true, w, r0, n, x, y, scale)
}
