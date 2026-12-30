#include "gcn-f32.cuh"
#include "gcn-q8.cuh"

#define GF_GROUPS 60  // one per CU
#define GF_GW     8   // waves of a group, two per SIMD
#define GF_ROWS   128 // rows of A in a tile, two per lane
#define GF_TW     16  // most rows of B of a wave
#define GF_TN     (GF_GW*GF_TW) // and of a tile
#define GF_KS     16  // values of a step: a cache line of each row

struct gf_args {
    const float * A, * B;
    float * C, * part;    // part: [tile][group of the tile][GF_TN][GF_ROWS]
    int M, N, ldb, ldc;
    int row, step; // bytes from a row of A to the next one, from a step to the next one
    int steps, tiles_m, tiles_n, parts; // steps of a tile, tiles over the rows of A and of B, most groups of a tile
};

// all steps of all tiles lie on one line that the groups share equally
static __host__ __device__ __forceinline__ int gf_first(const int i, const int64_t total) { return (int) (i*total/GF_GROUPS); }
static __host__ __device__ __forceinline__ int gf_group_of(const int s, const int64_t total) { return (int) (((s + 1ll)*GF_GROUPS - 1)/total); }

// With rows of a multiple of 4096 bytes the lines of a step all come from one channel of L2: they are laid out as [step][row] first.
// A lane copies a line, and both its row and its step differ from those of its neighbours
static __global__ void __launch_bounds__(64) gf_pack(const gf_args a, float * p) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const int i = blockIdx.x*64 + threadIdx.x, m = i%a.M, k = (i/a.M + m)%a.steps;
    if (i < a.M*a.steps) {
        const moe_gptr s = (moe_gptr) a.A + (size_t) m*a.row + k*a.step;
        const auto     d = (__attribute__((address_space(1))) moe_i4 *) (p + ((size_t) k*a.M + m)*GF_KS);
        const moe_i4   x0 = moe_gload<moe_i4>(s), x1 = moe_gload<moe_i4>(s + 16), x2 = moe_gload<moe_i4>(s + 32), x3 = moe_gload<moe_i4>(s + 48);
        d[0] = x0; d[1] = x1; d[2] = x2; d[3] = x3;
    }
#else
    GGML_UNUSED(a); GGML_UNUSED(p);
    NO_DEVICE_CODE;
#endif
}

// The waves of a group run the same rows of A at the same pace, each for its own rows of B: the first one brings a line of A to L1,
// the others find it there
static __global__ void __attribute__((amdgpu_num_vgpr(128))) __launch_bounds__(64*GF_GW) gf_gemm(const gf_args a) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const int lane = threadIdx.x & 63, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int64_t total = (int64_t) a.steps*a.tiles_m*a.tiles_n;
    int s = __builtin_amdgcn_readfirstlane(gf_first(blockIdx.x, total));
    const int end = __builtin_amdgcn_readfirstlane(gf_first(blockIdx.x + 1, total));

#pragma unroll 1
    while (s < end) {
        const int tile = s/a.steps, tn = tile/a.tiles_m, tm = tile%a.tiles_m;
        const int k0 = s - tile*a.steps, k1 = min(a.steps, k0 + end - s);
        const int u = tn*GF_GW + wave, parts = a.tiles_n*GF_GW;
        const int n0 = (int) ((uint32_t) u*(uint32_t) a.N/parts), cnt = (int) ((uint32_t) (u + 1)*(uint32_t) a.N/parts) - n0;
        const moe_gptr ab = (moe_gptr) a.A + (size_t) tm*GF_ROWS*a.row;
        const moe_sptr bb = (moe_sptr) (uintptr_t) (a.B + (size_t) n0*a.ldb);
        const size_t   bs = (size_t) a.ldb*4;
        const int      last = a.M - 1 - tm*GF_ROWS;
        const uint32_t v0 = (uint32_t) min(2*lane, last)*(uint32_t) a.row, v1 = (uint32_t) min(2*lane + 1, last)*(uint32_t) a.row;
        const uint32_t vp = min(lane, cnt - 1)*(uint32_t) a.ldb*4;

        moe_i4 nw[2][4];
        auto load = [&](const int k) MOE_INL {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                nw[0][i] = moe_gload<moe_i4>(ab + (size_t) (uint32_t) (k*a.step + i*16) + v0);
                nw[1][i] = moe_gload<moe_i4>(ab + (size_t) (uint32_t) (k*a.step + i*16) + v1);
            }
        };
        load(k0);
        int pf = moe_gload<int>((moe_gptr) (uintptr_t) bb + (size_t) (uint32_t) (min(k0 + 1, k1 - 1)*64) + vp);
        moe_i16 x0 = moe_sload_now<moe_i16>(bb + (size_t) (k0*64)), x1 = moe_sload_now<moe_i16>(bb + (size_t) (k0*64) + bs);

        float acc[2][GF_TW];
#pragma unroll
        for (int j = 0; j < GF_TW; j++) {
            acc[0][j] = acc[1][j] = 0.0f;
        }
#pragma unroll 1
        for (int k = k0; k < k1; k++) {
            const moe_i4 q[2][4] = { { nw[0][0], nw[0][1], nw[0][2], nw[0][3] }, { nw[1][0], nw[1][1], nw[1][2], nw[1][3] } };
            asm volatile("" :: "v"(pf));
            if (k + 1 < k1) {
                load(k + 1);
                pf = moe_gload<int>((moe_gptr) (uintptr_t) bb + (size_t) (uint32_t) (min(k + 2, k1 - 1)*64) + vp);
            }
            moe_sptr xq = bb + (size_t) (k*64);
            const moe_sptr xn = bb + (size_t) ((k + 1 < k1 ? k + 1 : k)*64);
            auto pair = [&](auto I) MOE_INL {
                constexpr int j = 2*decltype(I)::value;
                asm volatile("" : "+s"(xq) : "s"(x0), "s"(x1)); // see MOE_AFTER
                int nc = cnt;
                MOE_OPAQUE(nc);
                xq = j + 2 >= nc ? xn : xq + 2*bs;
                const moe_i16 y0 = moe_sload_now<moe_i16>(xq), y1 = moe_sload_now<moe_i16>(xq + bs);
                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for (int i = 0; i < 16; i++) { // a sum waits a cycle longer for its own last product, so four take turns
                    const float w0 = __int_as_float(q[0][i >> 2][i & 3]), w1 = __int_as_float(q[1][i >> 2][i & 3]);
                    acc[0][j]     = fmaf(__int_as_float(x0[i]), w0, acc[0][j]);
                    acc[1][j]     = fmaf(__int_as_float(x0[i]), w1, acc[1][j]);
                    acc[0][j + 1] = fmaf(__int_as_float(x1[i]), w0, acc[0][j + 1]);
                    acc[1][j + 1] = fmaf(__int_as_float(x1[i]), w1, acc[1][j + 1]);
                }
                asm volatile("" : "+v"(acc[0][j]), "+v"(acc[1][j]), "+v"(acc[0][j + 1]), "+v"(acc[1][j + 1])); // or the sums sink below the loop
                x0 = y0; x1 = y1;
            };
            moe_for<0, GF_TW/2>((cnt + 1) >> 1, pair);
        }

        char * o = (char *) (a.part + (size_t) (tile*a.parts + blockIdx.x - gf_group_of(tile*a.steps, total))*(GF_TN*GF_ROWS)) + (n0 - (int) ((uint32_t) tn*(uint32_t) a.N/a.tiles_n))*GF_ROWS*4;
        auto put = [&](auto I) MOE_INL {
            constexpr int j = decltype(I)::value;
            *(float2 *) (o + j*GF_ROWS*4 + (uint32_t) lane*8) = make_float2(acc[0][j], acc[1][j]);
        };
        moe_for<0, GF_TW>(cnt, put);
        s += k1 - k0;
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif
}

// a wave adds up the partial sums of four rows of B, in the order of the groups
static __global__ void __launch_bounds__(64) gf_reduce(const gf_args a) {
    const int tile = blockIdx.x, tn = tile/a.tiles_m, tm = tile%a.tiles_m;
    const int n0 = (int) ((uint32_t) tn*(uint32_t) a.N/a.tiles_n), cnt = (int) ((uint32_t) (tn + 1)*(uint32_t) a.N/a.tiles_n) - n0;
    const int lane = threadIdx.x, t = blockIdx.y*4 + (lane >> 5), m = (lane & 31)*4;
    if ((int) blockIdx.y*4 >= cnt) {
        return;
    }
    const int64_t total = (int64_t) a.steps*a.tiles_m*a.tiles_n;
    const int     n     = gf_group_of((tile + 1)*a.steps - 1, total) - gf_group_of(tile*a.steps, total) + 1;
    const float * p     = a.part + (size_t) tile*a.parts*(GF_TN*GF_ROWS) + t*GF_ROWS + m;
    float4 s0 = *(const float4 *) p, s1 = *(const float4 *) (p + 2*GF_ROWS);
    for (int i = 1; i < n; i++) {
        const float4 x0 = *(const float4 *) (p + (size_t) i*(GF_TN*GF_ROWS)), x1 = *(const float4 *) (p + (size_t) i*(GF_TN*GF_ROWS) + 2*GF_ROWS);
        s0.x += x0.x; s0.y += x0.y; s0.z += x0.z; s0.w += x0.w;
        s1.x += x1.x; s1.y += x1.y; s1.z += x1.z; s1.w += x1.w;
    }
    auto put = [&](const int tt, const float4 v) {
        const int c = tm*GF_ROWS + m;
        if (tt >= cnt) {
            return;
        }
        float * o = a.C + (size_t) (n0 + tt)*a.ldc + c;
        if (c + 0 < a.M) { o[0] = v.x; }
        if (c + 1 < a.M) { o[1] = v.y; }
        if (c + 2 < a.M) { o[2] = v.z; }
        if (c + 3 < a.M) { o[3] = v.w; }
    };
    put(t, s0);
    put(t + 2, s1);
}

static gf_args gf_make(const float * A, const float * B, float * C, const int M, const int N, const int K, const int lda, const int ldb, const int ldc, void * scratch) {
    gf_args a = {};
    a.A = A; a.B = B; a.C = C; a.part = (float *) scratch;
    a.M = M; a.N = N; a.row = lda*4; a.step = GF_KS*4; a.ldb = ldb; a.ldc = ldc;
    a.steps   = K/GF_KS;
    a.tiles_m = (M + GF_ROWS - 1)/GF_ROWS;
    a.tiles_n = (N + GF_TN - 1)/GF_TN;
    const int64_t total = (int64_t) a.steps*a.tiles_m*a.tiles_n;
    a.parts   = (int) (((int64_t) a.steps*GF_GROUPS + total - 1)/total) + 1;
    return a;
}

size_t ggml_cuda_gcn_f32_scratch(const float * A, const float * B, const int64_t M, const int64_t N, const int64_t K, const int64_t lda, const int64_t ldb) {
    static const bool off = getenv("GGML_CUDA_NO_GCN_F32") != nullptr;
    if (off || M < 64 || N < 64 || K < 256 || K%GF_KS || lda%4 || ldb%4 || (uintptr_t) A%16 || (uintptr_t) B%16 ||
            M*N > 3 << 19 || // the kernel with a tile per group is faster there
            (M + GF_ROWS)*lda*4 >= INT32_MAX || M*K*4 >= INT32_MAX || GF_TN*ldb*4 >= INT32_MAX || (M/GF_ROWS + 1)*(N/GF_TN + 1)*(K/GF_KS) >= INT32_MAX) {
        return 0;
    }
    const gf_args a = gf_make(A, B, nullptr, M, N, K, lda, ldb, M, nullptr);
    return ((size_t) a.tiles_m*a.tiles_n*a.parts*GF_TN*GF_ROWS + (size_t) M*K)*sizeof(float);
}

void ggml_cuda_gcn_f32_gemm(const float * A, const float * B, float * C, const int M, const int N, const int K, const int lda, const int ldb, const int ldc,
        void * scratch, cudaStream_t stream) {
    gf_args a = gf_make(A, B, C, M, N, K, lda, ldb, ldc, scratch);
    if (a.row%4096 == 0) {
        float * p = a.part + (size_t) a.tiles_m*a.tiles_n*a.parts*GF_TN*GF_ROWS;
        gf_pack<<<(M*a.steps + 63)/64, 64, 0, stream>>>(a, p);
        CUDA_CHECK(cudaGetLastError());
        a.A = p; a.row = GF_KS*4; a.step = M*GF_KS*4;
    }
    gf_gemm<<<GF_GROUPS, 64*GF_GW, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    gf_reduce<<<dim3(a.tiles_m*a.tiles_n, GF_TN/4), 64, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void __launch_bounds__(64) gf_dot(const float * A, const float * B, float * C, const int K, const int ldb, const int ldc) {
#if defined(GGML_USE_HIP) && defined(GCN)
    const int n = blockIdx.x, lane = threadIdx.x;
    const moe_gptr a = (moe_gptr) A, b = (moe_gptr) (B + (size_t) n*ldb);
    const uint32_t v = lane*16;
    typedef float f4 __attribute__((ext_vector_type(4)));
    float acc = 0.0f;
    for (int k = 0; k < K; k += 1024) { // four lines of 16 values per lane in flight
        f4 x[4], y[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            x[i] = moe_gload<f4>(a + (size_t) (uint32_t) (k*4 + i*1024) + v);
            y[i] = moe_gload<f4>(b + (size_t) (uint32_t) (k*4 + i*1024) + v);
        }
#pragma unroll
        for (int i = 0; i < 16; i++) {
            acc = fmaf(x[i >> 2][i & 3], y[i >> 2][i & 3], acc);
        }
    }
    acc = warp_reduce_sum<64>(acc);
    if (lane == 0) {
        C[(size_t) n*ldc] = acc;
    }
#else
    GGML_UNUSED(A); GGML_UNUSED(B); GGML_UNUSED(C); GGML_UNUSED(K); GGML_UNUSED(ldb); GGML_UNUSED(ldc);
    NO_DEVICE_CODE;
#endif
}

bool ggml_cuda_gcn_f32_dot(const float * A, const float * B, float * C, const int64_t N, const int64_t K, const int64_t ldb, const int64_t ldc, cudaStream_t stream) {
    static const bool off = getenv("GGML_CUDA_NO_GCN_F32") != nullptr;
    if (off || N < 64 || K%1024 || ldb%4 || (uintptr_t) A%16 || (uintptr_t) B%16) {
        return false;
    }
    gf_dot<<<N, 64, 0, stream>>>(A, B, C, K, ldb, ldc);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
