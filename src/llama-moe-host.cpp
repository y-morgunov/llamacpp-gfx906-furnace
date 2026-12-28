#include "llama-moe-host.h"

#include "llama-impl.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>

#if defined(__x86_64__) && defined(__linux__)

#include <fstream>
#include <string>
#include <immintrin.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

#define MH_AVX2 __attribute__((target("avx2,fma,f16c")))
#define MH_INL  MH_AVX2 inline __attribute__((always_inline))

static constexpr int MH_E = 2560, MH_H = 640, MH_USED = 10;

struct alignas(64) mh_vec { // n x 32 values: int8 and a scale for every 4 of them, sums of 32
    int8_t q[MH_E];
    float  s[MH_E/4];
    float  sum[MH_E/32 + 16];
};

MH_INL float mh_hsum(__m256 a) {
    __m128 b = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    b = _mm_add_ps(b, _mm_movehl_ps(b, b));
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_movehdup_ps(b)));
}
MH_INL __m256 mh_dot(__m256i w, const mh_vec & x, int c) { // 32 unsigned weights
    const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(w, _mm256_load_si256((const __m256i *) (x.q + c*32))), _mm256_set1_epi16(1));
    return _mm256_mul_ps(_mm256_cvtepi32_ps(p), _mm256_load_ps(x.s + c*8));
}
MH_INL __m256i mh_nibbles(const uint8_t * p) {
    const __m128i v = _mm_loadu_si128((const __m128i *) p), m = _mm_set1_epi8(15);
    return _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(v, 4), m), _mm_and_si128(v, m));
}
MH_AVX2 static void mh_sums(mh_vec & x, int n) {
    for (int c = 0; c < n; c++) {
        const __m256i q = _mm256_load_si256((const __m256i *) (x.q + c*32)), o = _mm256_set1_epi8(1);
        const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(o, q), _mm256_set1_epi16(1));
        x.sum[c] = mh_hsum(_mm256_mul_ps(_mm256_cvtepi32_ps(p), _mm256_load_ps(x.s + c*8)));
    }
}

// row r of a repacked Q4_K matrix with 640 rows of 2560: nibbles, scale and minimum of 32 weights, two fp16 for 256
MH_AVX2 static float mh_q4k(const uint8_t * w, int r, const mh_vec & x) {
    const uint8_t * nib = w + (size_t) r*1280, * sm = w + (size_t) MH_H*1280 + (size_t) r*160, * dd = w + (size_t) MH_H*1440 + (size_t) r*40;
    alignas(32) float dv[24];
    const __m256 d0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) dd)), d1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (dd + 16)));
    const __m128 d2 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) (dd + 32)));
    _mm256_store_ps(dv, d0);
    _mm256_store_ps(dv + 8, d1);
    _mm_store_ps(dv + 16, d2);
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, am = a0;
    for (int k = 0; k < 10; k++) {
        const __m128i s = _mm_loadu_si128((const __m128i *) (sm + k*16));
        const __m256  sc = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_and_si128(s, _mm_set1_epi16(255)))), mn = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_srli_epi16(s, 8)));
        alignas(32) float f[8];
        _mm256_store_ps(f, _mm256_mul_ps(sc, _mm256_broadcast_ss(dv + 2*k)));
        am = _mm256_fmadd_ps(_mm256_mul_ps(mn, _mm256_broadcast_ss(dv + 2*k + 1)), _mm256_loadu_ps(x.sum + 8*k), am);
        for (int c = 0; c < 8; c += 4) {
            const uint8_t * p = nib + (8*k + c)*16;
            a0 = _mm256_fmadd_ps(mh_dot(mh_nibbles(p),      x, 8*k + c),     _mm256_broadcast_ss(f + c),     a0);
            a1 = _mm256_fmadd_ps(mh_dot(mh_nibbles(p + 16), x, 8*k + c + 1), _mm256_broadcast_ss(f + c + 1), a1);
            a2 = _mm256_fmadd_ps(mh_dot(mh_nibbles(p + 32), x, 8*k + c + 2), _mm256_broadcast_ss(f + c + 2), a2);
            a3 = _mm256_fmadd_ps(mh_dot(mh_nibbles(p + 48), x, 8*k + c + 3), _mm256_broadcast_ss(f + c + 3), a3);
        }
        _mm_prefetch((const char *) (nib + 8*k*16 + 2560), _MM_HINT_T0);
        _mm_prefetch((const char *) (nib + 8*k*16 + 2624), _MM_HINT_T0);
    }
    return mh_hsum(_mm256_sub_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)), am));
}

// row r of a repacked Q5_1 matrix with 2560 rows of 640: nibbles, fifth bits, fp16 scale and minimum of 32 weights
MH_AVX2 static float mh_q51(const uint8_t * w, int r, const mh_vec & x) {
    const uint8_t * nib = w + (size_t) r*320, * hi = w + (size_t) MH_E*320 + (size_t) r*80, * dm = w + (size_t) MH_E*400 + (size_t) r*80;
    alignas(32) float d[40];
    for (int k = 0; k < 5; k++) {
        _mm256_store_ps(d + 8*k, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (dm + 16*k))));
    }
    // byte b of the low half: bit b % 4 of the low nibble of byte b/4, high half: of the high nibble
    const __m256i idx  = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3));
    const __m256i mask = _mm256_set_m128i(_mm_set1_epi32((int) 0x80402010u), _mm_set1_epi32(0x08040201));
    const __m256i b16  = _mm256_set1_epi8(16);
    __m256 a[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };
    float  m = 0.0f;
    for (int c = 0; c < 20; c += 4) {
        for (int k = 0; k < 4; k++) {
            int32_t h;
            memcpy(&h, hi + 4*(c + k), 4);
            const __m256i five = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(h), idx), mask), mask), b16);
            a[k] = _mm256_fmadd_ps(mh_dot(_mm256_or_si256(mh_nibbles(nib + 16*(c + k)), five), x, c + k), _mm256_broadcast_ss(d + 2*(c + k)), a[k]);
            m += d[2*(c + k) + 1]*x.sum[c + k];
        }
    }
    _mm_prefetch((const char *) (nib + 960),  _MM_HINT_T0);
    _mm_prefetch((const char *) (nib + 1024), _MM_HINT_T0);
    return mh_hsum(_mm256_add_ps(_mm256_add_ps(a[0], a[1]), _mm256_add_ps(a[2], a[3]))) + m;
}

// 4 values: silu(g)*u as int8 with a scale
static void mh_hidden(const float * g, const float * u, int8_t * q, float & s) {
    float v[4], m = 0.0f;
    for (int i = 0; i < 4; i++) {
        v[i] = g[i]/(1.0f + std::exp(-g[i]))*u[i];
        m    = std::max(m, std::fabs(v[i]));
    }
    s = m/127.0f;
    const float inv = m > 0.0f ? 127.0f/m : 0.0f;
    for (int i = 0; i < 4; i++) {
        q[i] = (int8_t) std::lrintf(v[i]*inv);
    }
}

struct mh_part { // rows of a thread
    static int at(int n, int t, int nt) { return (int) ((int64_t) n*t/nt); }
};
// first half: units [160*n*t/nt, ...) of the hidden values of n experts
static void mh_first(const llama_moe_host_layer & l, const mh_vec & x, const int32_t * e, int n, mh_vec * h, int t, int nt) {
    for (int k = mh_part::at(n*MH_H/4, t, nt); k < mh_part::at(n*MH_H/4, t + 1, nt); k++) {
        const int i = k/(MH_H/4), u = k % (MH_H/4);
        const uint8_t * wg = l.w[0] + e[i]*l.stride[0], * wu = l.w[1] + e[i]*l.stride[1];
        float g[4], v[4];
        for (int j = 0; j < 4; j++) {
            g[j] = mh_q4k(wg, 4*u + j, x);
        }
        for (int j = 0; j < 4; j++) {
            v[j] = mh_q4k(wu, 4*u + j, x);
        }
        mh_hidden(g, v, h[i].q + 4*u, h[i].s[u]);
    }
}
static void mh_second(const llama_moe_host_layer & l, const mh_vec * h, const int32_t * e, const float * wt, int n, float * out, int t, int nt) {
    thread_local mh_vec own[MH_USED];
    for (int i = 0; i < n; i++) { // a copy in the own cache
        memcpy(own[i].q, h[i].q, MH_H);
        memcpy(own[i].s, h[i].s, MH_H);
        mh_sums(own[i], MH_H/32);
    }
    const int a = mh_part::at(MH_E/16, t, nt)*16, b = mh_part::at(MH_E/16, t + 1, nt)*16;
    alignas(64) float y[MH_E];
    std::fill(y + a, y + b, 0.0f);
    for (int i = 0; i < n; i++) {
        const uint8_t * w = l.w[2] + e[i]*l.stride[2];
        for (int r = a; r < b; r++) {
            y[r] += wt[i]*mh_q51(w, r, own[i]);
        }
    }
    memcpy(out + a, y + a, (b - a)*sizeof(float));
}

void llama_moe_host_compute(const llama_moe_host_layer & l, const uint32_t * u, const int32_t * e, const float * wt, int n, float * out) {
    mh_vec x, h[MH_USED];
    for (int i = 0; i < MH_E/4; i++) {
        memcpy(x.q + 4*i, u + 2*i, 4);
        memcpy(x.s + i, u + 2*i + 1, 4);
    }
    mh_sums(x, MH_E/32);
    mh_first(l, x, e, n, h, 0, 1);
    mh_second(l, h, e, wt, n, out, 0, 1);
}

// ---- batches: the input has a scale for 32 values, as the kernels for batches have it

struct alignas(64) mh_bvec {
    int8_t q[MH_E];
    float  d[MH_E/32 + 16], s[MH_E/32 + 16]; // scale, scale times sum
};

MH_AVX2 static void mh_bquant(const float * v, int n, mh_bvec & o) {
    const __m256 sign = _mm256_set1_ps(-0.0f), half = _mm256_set1_ps(0.5f);
    const __m256i ones8 = _mm256_set1_epi8(1), ones16 = _mm256_set1_epi16(1), order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int c = 0; c < n/32; c++, v += 32) {
        __m256 m = _mm256_setzero_ps();
        for (int k = 0; k < 4; k++) {
            m = _mm256_max_ps(m, _mm256_andnot_ps(sign, _mm256_loadu_ps(v + 8*k)));
        }
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        h = _mm_max_ss(h, _mm_movehdup_ps(h));
        const float d = _mm_cvtss_f32(h)/127.0f;
        const __m256 dv = _mm256_set1_ps(d > 0.0f ? d : 1.0f);
        __m256i i[4];
        for (int k = 0; k < 4; k++) { // half away from zero
            const __m256 r = _mm256_div_ps(_mm256_loadu_ps(v + 8*k), dv);
            i[k] = _mm256_cvttps_epi32(_mm256_add_ps(r, _mm256_or_ps(_mm256_and_ps(r, sign), half)));
        }
        const __m256i q = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(_mm256_packs_epi32(i[0], i[1]), _mm256_packs_epi32(i[2], i[3])), order);
        _mm256_store_si256((__m256i *) (o.q + 32*c), q);
        __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, q), ones16);
        __m128i t = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
        t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0x4E));
        t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1));
        // the kernels keep both as fp16
        o.d[c] = _cvtsh_ss(_cvtss_sh(d, 0));
        o.s[c] = _cvtsh_ss(_cvtss_sh(d*_mm_cvtsi128_si32(t), 0));
    }
    for (int c = n/32; c % 8 != 0; c++) {
        o.d[c] = o.s[c] = 0.0f;
    }
}

struct alignas(64) mh_brow { // a row of weights: value = f*w + m
    uint8_t w[MH_E];
    float   f[MH_E/32 + 16], m[MH_E/32 + 16];
};

MH_AVX2 static void mh_brow_q4k(const uint8_t * w, int r, mh_brow & o) {
    const uint8_t * nib = w + (size_t) r*1280, * sm = w + (size_t) MH_H*1280 + (size_t) r*160, * dd = w + (size_t) MH_H*1440 + (size_t) r*40;
    alignas(32) float dv[24];
    _mm256_store_ps(dv,      _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) dd)));
    _mm256_store_ps(dv + 8,  _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (dd + 16))));
    _mm_store_ps   (dv + 16, _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) (dd + 32))));
    for (int k = 0; k < 10; k++) {
        const __m128i s = _mm_loadu_si128((const __m128i *) (sm + k*16));
        _mm256_store_ps(o.f + 8*k, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_and_si128(s, _mm_set1_epi16(255)))), _mm256_broadcast_ss(dv + 2*k)));
        _mm256_store_ps(o.m + 8*k, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_srli_epi16(s, 8))), _mm256_set1_ps(-dv[2*k + 1])));
        for (int c = 0; c < 8; c++) {
            _mm256_store_si256((__m256i *) (o.w + (8*k + c)*32), mh_nibbles(nib + (8*k + c)*16));
        }
        _mm_prefetch((const char *) (nib + 8*k*16 + 2560), _MM_HINT_T0);
        _mm_prefetch((const char *) (nib + 8*k*16 + 2624), _MM_HINT_T0);
    }
}

MH_AVX2 static void mh_brow_q51(const uint8_t * w, int r, mh_brow & o) {
    const uint8_t * nib = w + (size_t) r*320, * hi = w + (size_t) MH_E*320 + (size_t) r*80, * dm = w + (size_t) MH_E*400 + (size_t) r*80;
    const __m256i idx  = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3));
    const __m256i mask = _mm256_set_m128i(_mm_set1_epi32((int) 0x80402010u), _mm_set1_epi32(0x08040201));
    const __m256i b16  = _mm256_set1_epi8(16), even = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
    for (int k = 0; k < 5; k++) {
        const __m256 d = _mm256_permutevar8x32_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (dm + 16*k))), even);
        _mm_storeu_ps(o.f + 4*k, _mm256_castps256_ps128(d));
        _mm_storeu_ps(o.m + 4*k, _mm256_extractf128_ps(d, 1));
    }
    _mm_store_ps(o.f + 20, _mm_setzero_ps());
    _mm_store_ps(o.m + 20, _mm_setzero_ps());
    for (int c = 0; c < 20; c++) {
        int32_t h;
        memcpy(&h, hi + 4*c, 4);
        const __m256i five = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(h), idx), mask), mask), b16);
        _mm256_store_si256((__m256i *) (o.w + 32*c), _mm256_or_si256(mh_nibbles(nib + 16*c), five));
    }
    _mm_prefetch((const char *) (nib + 960),  _MM_HINT_T0);
    _mm_prefetch((const char *) (nib + 1024), _MM_HINT_T0);
}

template <int N> MH_AVX2 static float mh_bdot(const mh_brow & w, const mh_bvec & x) { // N x 32 values
    alignas(32) float f[N + 8];
    __m256 m = _mm256_setzero_ps(), a[4] = { m, m, m, m };
    int c = 0;
    for (; c < N; c += 8) { // zeros after the last scale
        _mm256_store_ps(f + c, _mm256_mul_ps(_mm256_load_ps(w.f + c), _mm256_load_ps(x.d + c)));
        m = _mm256_fmadd_ps(_mm256_load_ps(w.m + c), _mm256_load_ps(x.s + c), m);
    }
    const __m256i one = _mm256_set1_epi16(1);
    for (c = 0; c < N; c += 4) {
#pragma GCC unroll 4
        for (int k = 0; k < 4; k++) {
            const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_load_si256((const __m256i *) (w.w + 32*(c + k))), _mm256_load_si256((const __m256i *) (x.q + 32*(c + k)))), one);
            a[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_broadcast_ss(f + c + k), a[k]);
        }
    }
    return mh_hsum(_mm256_add_ps(m, _mm256_add_ps(_mm256_add_ps(a[0], a[1]), _mm256_add_ps(a[2], a[3]))));
}

MH_AVX2 static void mh_silu_mul(float * g, const float * u, int n) { // g = silu(g)*u, exp() as in ggml
    for (int i = 0; i < n; i += 8) {
        const __m256 v = _mm256_loadu_ps(g + i), x = _mm256_max_ps(_mm256_min_ps(_mm256_sub_ps(_mm256_setzero_ps(), v), _mm256_set1_ps(80.0f)), _mm256_set1_ps(-80.0f));
        const __m256 n8 = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256 b  = _mm256_fnmadd_ps(n8, _mm256_set1_ps(1.42860677e-6f), _mm256_fnmadd_ps(n8, _mm256_set1_ps(0.693145752f), x));
        __m256 p = _mm256_set1_ps(1.0f/720);
        for (float c : { 1.0f/120, 1.0f/24, 1.0f/6, 0.5f, 1.0f, 1.0f }) {
            p = _mm256_fmadd_ps(p, b, _mm256_set1_ps(c));
        }
        const __m256 e = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(p), _mm256_slli_epi32(_mm256_cvtps_epi32(n8), 23)));
        _mm256_storeu_ps(g + i, _mm256_mul_ps(_mm256_div_ps(v, _mm256_add_ps(_mm256_set1_ps(1.0f), e)), _mm256_loadu_ps(u + i)));
    }
}

struct mh_batch_state {
    std::vector<mh_bvec> x;       // by token
    std::vector<uint8_t> used;
    std::atomic<int>     next{0};

    void start(const llama_moe_host_batch & b) {
        if ((int) x.size() < b.n_tokens) {
            x = std::vector<mh_bvec>(b.n_tokens);
        }
        used.assign(b.n_tokens, 0);
        for (const auto & u : b.uses) {
            used[u.token] = 1;
        }
        next.store(0);
    }
    void inputs(const llama_moe_host_batch & b) {
        for (int t; (t = next.fetch_add(1)) < b.n_tokens; ) {
            if (used[t]) {
                mh_bquant(b.x + (size_t) t*MH_E, MH_E, x[t]);
            }
        }
    }
    void experts(const llama_moe_host_batch & b) {
        static constexpr int B = 16; // uses at a time
        thread_local mh_brow row;
        thread_local mh_bvec h[B];
        thread_local float   g[B][MH_H], v[B][MH_H];
        for (int j; (j = next.fetch_add(1)) < (int) b.experts.size(); ) {
            const int32_t e = b.experts[j];
            for (int a = b.first[j]; a < b.first[j + 1]; a += B) {
                const auto * u = b.uses.data() + a;
                const int    n = std::min(B, b.first[j + 1] - a);
                for (int k = 0; k < 2; k++) {
                    const uint8_t * w = b.w[k] + e*b.stride[k];
                    for (int r = 0; r < MH_H; r++) {
                        mh_brow_q4k(w, r, row);
                        for (int i = 0; i < n; i++) {
                            (k == 0 ? g : v)[i][r] = mh_bdot<MH_E/32>(row, x[u[i].token]);
                        }
                    }
                }
                for (int i = 0; i < n; i++) {
                    mh_silu_mul(g[i], v[i], MH_H);
                    mh_bquant(g[i], MH_H, h[i]);
                }
                const uint8_t * w = b.w[2] + e*b.stride[2];
                for (int r = 0; r < MH_E; r++) {
                    mh_brow_q51(w, r, row);
                    for (int i = 0; i < n; i++) {
                        b.y[(size_t) u[i].row*MH_E + r] = u[i].weight*mh_bdot<MH_H/32>(row, h[i]);
                    }
                }
            }
        }
    }
};

void llama_moe_host_compute_batch(llama_moe_host_batch & b, int n_threads) {
    mh_batch_state s;
    s.start(b);
    s.inputs(b);
    s.next.store(0);
    std::vector<std::thread> th;
    for (int i = 0; i < n_threads; i++) {
        th.emplace_back([&] { s.experts(b); });
    }
    for (auto & t : th) {
        t.join();
    }
}

// A core that has not used 256-bit instructions for a while needs hundreds of us to get back to full speed: those who wait use some
static inline void mh_relax() {
    asm volatile("vfmadd231ps %%ymm1, %%ymm1, %%ymm0\n\tvpmaddubsw %%ymm1, %%ymm1, %%ymm2\n\tvpmaddwd %%ymm2, %%ymm2, %%ymm2\n\tpause" ::: "xmm0", "xmm2");
}

// the threads of a NUMA node, for the layers whose experts are in its memory
struct mh_team {
    std::vector<int> cpus;  // one per thread
    int nt = 0;
    std::vector<std::thread> th;

    std::mutex              mu;
    std::condition_variable cv, cv_idle;
    std::deque<std::vector<llama_moe_host_layer>> jobs;
    std::deque<std::shared_ptr<llama_moe_host_batch>> batches;
    std::atomic<int> n_jobs{0};
    std::vector<llama_moe_host_use> log;
    bool busy = false;

    // the layer that all threads work on
    alignas(64) std::atomic<uint32_t> step{0};      // odd: first half, even: second one
    alignas(64) std::atomic<int>      left{0};      // threads that are not done with it
    alignas(64) std::atomic<int>      state{0};     // 1: a launch is under way, the threads do not sleep, -1: end
    alignas(64) llama_moe_host_layer  cur = {};
    int     n = 0;
    int32_t e[MH_USED] = {};
    float   wt[MH_USED] = {};
    mh_vec  x, h[MH_USED];

    // us: weights and input are there, first half, second one; by the number of experts
    struct { int64_t n, us[3]; } stats[MH_USED + 1] = {};

    explicit mh_team(std::vector<int> c) : cpus(std::move(c)), nt((int) cpus.size()) {
        th.emplace_back([this] { lead(); });
        for (int t = 1; t < nt; t++) {
            th.emplace_back([this, t] { follow(t); });
        }
    }
    ~mh_team() {
        {
            std::lock_guard<std::mutex> lock(mu);
            state.store(-1);
        }
        cv.notify_all();
        for (auto & t : th) {
            t.join();
        }
    }
    void pin(int t) const {
        cpu_set_t s;
        CPU_ZERO(&s);
        CPU_SET(cpus[t], &s);
        sched_setaffinity(0, sizeof(s), &s);
    }
    const llama_moe_host_batch * bat = nullptr;
    mh_batch_state bs;
    int64_t n_batches = 0, n_batch_experts = 0, n_batch_uses = 0, us_batch = 0;
    void work(int t, uint32_t k) {
        if (bat != nullptr) {
            if (k & 1) {
                bs.inputs(*bat);
            } else {
                bs.experts(*bat);
            }
        } else if (k & 1) {
            mh_first(cur, x, e, n, h, t, nt);
        } else {
            mh_second(cur, h, e, wt, n, cur.res, t, nt);
        }
    }
    void all(uint32_t k) { // the leader is thread 0
        left.store(nt - 1, std::memory_order_relaxed);
        step.store(k, std::memory_order_release);
        work(0, k);
        while (left.load(std::memory_order_acquire) != 0) {
            _mm_pause();
        }
    }
    void follow(int t) {
        pin(t);
        uint32_t seen = 0;
        for (;;) {
            uint32_t k;
            int spins = 0;
            while ((k = step.load(std::memory_order_acquire)) == seen) {
                mh_relax();
                if (++spins > 4096 && state.load(std::memory_order_relaxed) != 1) {
                    std::unique_lock<std::mutex> lock(mu);
                    cv.wait(lock, [&] { return state.load() != 0 || step.load() != seen; });
                    if (state.load() < 0) {
                        return;
                    }
                    spins = 0;
                }
            }
            seen = k;
            work(t, k);
            left.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
    static bool dropped(const llama_moe_host_layer & l) {
        return l.stop && (int32_t) (__atomic_load_n(l.stop, __ATOMIC_ACQUIRE) - l.seq) >= 0;
    }
    bool layer(const llama_moe_host_layer & l, llama_moe_host_use & u) { // false: nobody needs it
        volatile uint32_t * r = l.req;
        float w[MH_USED];
        u.il = l.il;
        for (int k = 0; k < MH_USED/2; k++) {
            while ((r[4*k + 3] & 0xFF) != l.tok) {
                if (dropped(l)) {
                    return false;
                }
                mh_relax();
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            u.ids[2*k]     = r[4*k];
            u.ids[2*k + 1] = r[4*k + 2];
            const uint32_t a = r[4*k + 1], b = r[4*k + 3] & 0xFFFFFF00u;
            memcpy(w + 2*k, &a, 4);
            memcpy(w + 2*k + 1, &b, 4);
            r[4*k + 3] = 0;
        }
        n = 0;
        for (int k = 0; k < MH_USED; k++) {
            if ((u.ids[k] & 0x10000u) == 0) {
                e[n]    = (int32_t) (u.ids[k] & 0xFFFF);
                wt[n++] = w[k];
            }
        }
        if (n == 0) {
            return true;
        }
        cur = l;
        const int64_t t0 = ggml_time_us();
        volatile uint32_t * v = l.req + 32;
        for (int i = 0; i < MH_E/4; i++) {
            uint32_t s;
            while (((s = v[2*i + 1]) & 0xFF) != l.tok) {
                if (dropped(l)) {
                    return false;
                }
                _mm_pause();
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint32_t q = v[2*i];
            s &= 0xFFFFFF00u;
            memcpy(x.q + 4*i, &q, 4);
            memcpy(x.s + i, &s, 4);
            v[2*i + 1] = 0;
        }
        mh_sums(x, MH_E/32);
        const uint32_t k = step.load(std::memory_order_relaxed);
        const int64_t t1 = ggml_time_us();
        all(k + 1);
        const int64_t t2 = ggml_time_us();
        all(k + 2);
        const int64_t t3 = ggml_time_us();
        stats[n].n++;
        stats[n].us[0] += t1 - t0;
        stats[n].us[1] += t2 - t1;
        stats[n].us[2] += t3 - t2;
        _mm_sfence();
        ((std::atomic<uint32_t> *) (l.res - 16))->store(l.seq, std::memory_order_release);
        return true;
    }
    void do_batch(const llama_moe_host_batch & b) {
        const int64_t t0 = ggml_time_us();
        bs.start(b);
        bat = &b;
        const uint32_t k = step.load(std::memory_order_relaxed);
        all(k + 1);
        bs.next.store(0);
        all(k + 2);
        bat = nullptr;
        __atomic_store_n(b.done, b.seq, __ATOMIC_RELEASE);
        n_batches++;
        n_batch_experts += b.experts.size();
        n_batch_uses    += b.uses.size();
        us_batch        += ggml_time_us() - t0;
    }
    void lead() { // tokens in flight are at different layers: whichever has a request is served, the oldest one first
        pin(0);
        struct work { std::vector<llama_moe_host_layer> l; size_t at; };
        std::deque<work> run;
        for (;;) {
            if (run.empty() || n_jobs.load(std::memory_order_acquire) > 0) {
                std::unique_lock<std::mutex> lock(mu);
                if (run.empty() && jobs.empty() && batches.empty()) {
                    busy = false;
                    cv_idle.notify_all();
                    // tokens follow each other: the threads stay awake for a while
                    if (!cv.wait_for(lock, std::chrono::milliseconds(20), [&] { return !jobs.empty() || !batches.empty() || state.load() < 0; })) {
                        state.store(0);
                        cv.wait(lock, [&] { return !jobs.empty() || !batches.empty() || state.load() < 0; });
                    }
                }
                if (state.load() < 0) {
                    return;
                }
                while (!jobs.empty()) {
                    run.push_back({ std::move(jobs.front()), 0 });
                    jobs.pop_front();
                }
                n_jobs.store(0, std::memory_order_relaxed);
                while (!batches.empty()) {
                    const auto b = batches.front();
                    batches.pop_front();
                    lock.unlock();
                    do_batch(*b);
                    lock.lock();
                }
            }
            bool any = false;
            for (auto w = run.begin(); w != run.end() && !any; ++w) {
                const llama_moe_host_layer & l = w->l[w->at];
                if (dropped(l)) {
                    run.erase(w);
                    any = true;
                    break;
                }
                if ((((volatile uint32_t *) l.req)[3] & 0xFF) != l.tok) {
                    continue;
                }
                any = true;
                llama_moe_host_use u;
                if (!layer(l, u)) {
                    continue; // the next round drops it
                }
                {
                    std::lock_guard<std::mutex> lock(mu);
                    log.push_back(u);
                }
                if (++w->at == w->l.size()) {
                    run.erase(w);
                    break;
                }
            }
            if (!any) {
                mh_relax();
            }
        }
    }
};

struct llama_moe_host::impl {
    std::vector<int> nodes;                         // node of a team
    std::vector<std::unique_ptr<mh_team>> teams;
};

static int mh_node_of(const void * p) { // -1: not known
    int node = -1;
    return syscall(SYS_get_mempolicy, &node, nullptr, 0, p, 3 /* MPOL_F_NODE | MPOL_F_ADDR */) == 0 ? node : -1;
}

// one CPU of every core of a node
static std::vector<int> mh_cores(int node) {
    std::vector<int> r;
    for (int c = 0; c < CPU_SETSIZE; c++) {
        const std::string dir = "/sys/devices/system/cpu/cpu" + std::to_string(c);
        std::ifstream f(dir + "/topology/thread_siblings_list");
        int first = -1;
        if (!f) {
            break;
        }
        if (access((dir + "/node" + std::to_string(node)).c_str(), F_OK) == 0 && f >> first && first == c) {
            r.push_back(c);
        }
    }
    return r;
}

bool llama_moe_host::supported() {
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
}

llama_moe_host::llama_moe_host(int n_threads) : p(new impl) {
    for (int node = 0; node < 64; node++) {
        std::vector<int> c = mh_cores(node);
        if (!c.empty()) {
            std::reverse(c.begin(), c.end()); // the first core is left to others
            c.resize(std::min((int) c.size(), std::max(1, n_threads)));
            p->nodes.push_back(node);
            p->teams.push_back(std::make_unique<mh_team>(std::move(c)));
        }
    }
    if (p->teams.empty()) {
        p->nodes.push_back(-1);
        p->teams.push_back(std::make_unique<mh_team>(std::vector<int> { 0 }));
    }
}

llama_moe_host::~llama_moe_host() {
    wait();
    for (size_t k = 0; k < p->teams.size(); k++) {
        const mh_team & t = *p->teams[k];
        if (t.n_batches > 0) {
            LLAMA_LOG_INFO("%s: node %d, prompts: %lld layers, %.0f experts and %.0f uses of a layer in %.2f ms\n", __func__, p->nodes[k], (long long) t.n_batches,
                (double) t.n_batch_experts/t.n_batches, (double) t.n_batch_uses/t.n_batches, t.us_batch/1e3/t.n_batches);
        }
        for (int i = 1; i <= MH_USED; i++) {
            const auto & s = p->teams[k]->stats[i];
            if (s.n > 0) {
                LLAMA_LOG_INFO("%s: node %d, %2d experts of a layer: %7lld times, us: input %.0f, gate and up %.0f, down %.0f\n", __func__, p->nodes[k], i, (long long) s.n,
                    (double) s.us[0]/s.n, (double) s.us[1]/s.n, (double) s.us[2]/s.n);
            }
        }
    }
}

void llama_moe_host::launch(std::vector<llama_moe_host_layer> layers) {
    std::vector<std::vector<llama_moe_host_layer>> part(p->teams.size());
    for (const auto & l : layers) {
        const int  node = mh_node_of(l.w[0]);
        const auto it   = std::find(p->nodes.begin(), p->nodes.end(), node);
        part[it == p->nodes.end() ? 0 : it - p->nodes.begin()].push_back(l);
    }
    for (size_t k = 0; k < part.size(); k++) {
        mh_team & t = *p->teams[k];
        if (part[k].empty()) {
            continue;
        }
        {
            std::lock_guard<std::mutex> lock(t.mu);
            t.jobs.push_back(std::move(part[k]));
            t.n_jobs.fetch_add(1, std::memory_order_release);
            t.busy = true;
            t.state.store(1);
        }
        t.cv.notify_all();
    }
}

void llama_moe_host::batch(std::shared_ptr<llama_moe_host_batch> b) {
    const auto it = std::find(p->nodes.begin(), p->nodes.end(), mh_node_of(b->w[0]));
    mh_team & t = *p->teams[it == p->nodes.end() ? 0 : it - p->nodes.begin()];
    {
        std::lock_guard<std::mutex> lock(t.mu);
        t.batches.push_back(std::move(b));
        t.n_jobs.fetch_add(1, std::memory_order_release);
        t.busy = true;
        t.state.store(1);
    }
    t.cv.notify_all();
}

void llama_moe_host::used(std::vector<llama_moe_host_use> & out) {
    for (auto & t : p->teams) {
        std::lock_guard<std::mutex> lock(t->mu);
        out.insert(out.end(), t->log.begin(), t->log.end());
        t->log.clear();
    }
}

void llama_moe_host::wait() {
    for (auto & t : p->teams) {
        std::unique_lock<std::mutex> lock(t->mu);
        t->cv_idle.wait(lock, [&] { return !t->busy; });
    }
}

#else

struct llama_moe_host::impl {};
bool llama_moe_host::supported() { return false; }
llama_moe_host::llama_moe_host(int) {}
llama_moe_host::~llama_moe_host() = default;
void llama_moe_host::launch(std::vector<llama_moe_host_layer>) {}
void llama_moe_host::used(std::vector<llama_moe_host_use> &) {}
void llama_moe_host::batch(std::shared_ptr<llama_moe_host_batch>) {}
void llama_moe_host_compute_batch(llama_moe_host_batch &, int) {}
void llama_moe_host::wait() {}
void llama_moe_host_compute(const llama_moe_host_layer &, const uint32_t *, const int32_t *, const float *, int, float *) {}

#endif
