#include "gcn-ds1-host.h"
#include "gcn-iq-cpu.h"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <sched.h>

static constexpr int DH_U = 16, DH_N = IQ_USED*5; // hidden units of a piece of work, shares of a node

// one CPU of every core of a node, the first core is left to others
static std::vector<int> dh_cores(const int node) {
    std::vector<int> r;
    for (int c = 0; c < CPU_SETSIZE; c++) {
        const std::string dir = "/sys/devices/system/cpu/cpu" + std::to_string(c);
        std::ifstream f(dir + "/topology/thread_siblings_list");
        int first = -1;
        if (!f) {
            break;
        }
        if (std::ifstream(dir + "/node" + std::to_string(node) + "/cpulist") && f >> first && first == c) {
            r.push_back(c);
        }
    }
    if (r.size() > 1) {
        r.erase(r.begin());
    }
    return r;
}

struct dh_team {
    const ds1_host_area a;
    float * const y[2];                          // of the first and of the second half of the output
    const int j, n_layer;
    const std::vector<int> cpus;
    const int nt;
    std::vector<ds1_host_layer> layers;

    std::atomic<uint32_t> seq { 0 }, over { 0 }; // the launch in flight, the last finished one
    std::atomic<bool>     clean { true }, quit { false }, asleep { false };
    std::atomic<uint32_t> step { 0 };
    std::atomic<int>      left { 0 };
    std::mutex              mu;
    std::condition_variable cv;
    std::vector<std::thread> th;

    // the layer in work
    const ds1_host_layer * l = nullptr;
    uint32_t tok = 0;
    int      n = 0;
    float    r = 0.0f, wt[DH_N];
    const uint8_t * e[DH_N];                     // shares
    uint8_t  cpu[DH_N + 1] = {};
    iqk_vec  x;
    alignas(64) float h[DH_N][256];

    int64_t n_layers = 0, n_shares = 0, us_in = 0, us_gu = 0, us_down = 0;

    dh_team(const int j, const ds1_host_area * areas, int n_layer, std::vector<int> c) : a(areas[j]), y { areas[0].y, areas[1].y }, j(j), n_layer(n_layer), cpus(std::move(c)), nt((int) cpus.size()), layers(n_layer) {
        th.emplace_back([this] { lead(); });
        for (int t = 1; t < nt; t++) {
            th.emplace_back([this, t] { follow(t); });
        }
    }
    ~dh_team() {
        {
            std::lock_guard<std::mutex> lock(mu);
            quit = true;
        }
        cv.notify_all();
        for (auto & t : th) {
            t.join();
        }
        if (n_layers > 0) {
            GGML_LOG_INFO("ds1_host: node %d, %d threads: %lld layers with %.2f shares, us: input %.0f, gate and up %.0f, down %.0f\n", a.node, nt, (long long) n_layers,
                (double) n_shares/n_layers, (double) us_in/n_layers, (double) us_gu/n_layers, (double) us_down/n_layers);
        }
    }
    void pin(const int t) const {
        cpu_set_t s;
        CPU_ZERO(&s);
        CPU_SET(cpus[t], &s);
        sched_setaffinity(0, sizeof(s), &s);
    }
    static int part(const int n, const int t, const int nt) { return (int) ((int64_t) n*t/nt); }

    void first(const int t) { // hidden units
        const size_t row = iq_row(l->gate_up);
        for (int k = part(n*256/DH_U, t, nt); k < part(n*256/DH_U, t + 1, nt); k++) {
            const int i = k/(256/DH_U), r0 = (k - i*(256/DH_U))*DH_U;
            float g[DH_U], v[DH_U];
            iqk_rows(l->gate_up, e[i],           r0, DH_U, x, g);
            iqk_rows(l->gate_up, e[i] + 256*row, r0, DH_U, x, v);
            for (int q = 0; q < DH_U; q++) {
                const float f = std::min(g[q]*r, l->limit);
                h[i][r0 + q] = f/(1.0f + std::exp(-f))*std::max(std::min(v[q]*r, l->limit), -l->limit);
            }
        }
    }
    void second(const int t) { // own rows of down
        static thread_local iqk_vec hv;
        static thread_local struct { alignas(64) float y[IQ_NE]; } o;
        const size_t gu = (size_t) 512*iq_row(l->gate_up);
        const int r0 = part(IQ_NE/16, t, nt)*16, r1 = part(IQ_NE/16, t + 1, nt)*16;
        std::fill(o.y + r0, o.y + r1, 0.0f);
        for (int i = 0; i < n; i++) {
            iqk_quant(h[i], 256, hv);
            iqk_cols(l->down, e[i] + gu, r0, r1 - r0, hv, o.y, wt[i]);
        }
        for (int k = r0; k < r1; k += 4) {
            uint32_t v;
            memcpy(&v, o.y + k + 3, 4);
            v = (v & 0xFFFFFF00u) | tok;
            memcpy(o.y + k + 3, &v, 4);
            _mm_store_ps(y[k >= IQ_NE/2] + (size_t) j*IQ_NE + k, _mm_load_ps(o.y + k)); // 16 bytes at a time: the card looks at the token only
        }
    }
    void all(const uint32_t k) {
        left.store(nt - 1, std::memory_order_relaxed);
        step.store(k, std::memory_order_release);
        k & 1 ? first(0) : second(0);
        while (left.load(std::memory_order_acquire) != 0) {
            _mm_pause();
        }
    }
    void sleep(std::unique_lock<std::mutex> & lock, const uint32_t seen_seq) {
        cv.wait(lock, [&] { return quit.load() || seq.load() != seen_seq; });
    }
    void follow(const int t) {
        pin(t);
        uint32_t seen = 0;
        for (;;) {
            uint32_t k, q = seq.load(std::memory_order_relaxed);
            int64_t  t0 = 0;
            for (int spins = 1; (k = step.load(std::memory_order_acquire)) == seen; spins++) {
                _mm_pause();
                if ((spins & 4095) == 0) { // tokens follow each other: awake for a while
                    const int64_t now = ggml_time_us();
                    const uint32_t c = seq.load(std::memory_order_relaxed);
                    if (quit.load(std::memory_order_relaxed)) {
                        return;
                    }
                    if (t0 == 0 || c != q || over.load(std::memory_order_relaxed) != c) {
                        t0 = now;
                        q  = c;
                    } else if (now - t0 > 20000) {
                        std::unique_lock<std::mutex> lock(mu);
                        sleep(lock, q);
                        t0 = 0;
                    }
                }
            }
            seen = k;
            k & 1 ? first(t) : second(t);
            left.fetch_sub(1, std::memory_order_acq_rel);
        }
    }

    void serve(const int il, const uint32_t seq) {
        volatile uint32_t * q = a.req + (size_t) il*16;
        tok = ds1_host::token(seq, il);
        for (int k = 1; k < 16; k += 2) { // 16 bytes arrive at once, the four of them do not
            while ((q[k] & 0xFF) != tok) {
                _mm_pause();
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        l = &layers[il];
        int all_shares = 0;
        for (int i = 0; i < IQ_USED; i++) {
            const uint32_t id = q[2*i];
            GGML_ASSERT(id < IQ_NEXP);
            all_shares += l->expert[id] ? iq_first(id, j + 1) - iq_first(id, j) : 0;
        }
        int skip = all_shares - cpu[all_shares];
        n = 0;
        for (int i = 0; i < IQ_USED; i++) {
            const uint32_t id = q[2*i], w = q[2*i + 1] & 0xFFFFFF00u;
            for (int s = 0; l->expert[id] && s < iq_first(id, j + 1) - iq_first(id, j); s++) {
                if (skip-- <= 0) {
                    e[n] = l->expert[id] + (size_t) s*iq_share(l->gate_up, l->down);
                    memcpy(wt + n++, &w, 4);
                }
            }
        }
        const uint32_t rb = q[12];
        memcpy(&r, &rb, 4);
        for (int k = 1; k < 16; k += 2) {
            q[k] = 0;
        }
        if (n == 0) {
            return;
        }
        const int64_t t0 = ggml_time_us();
        alignas(64) float v[IQ_NE];
        read(v);
        iqk_quant(v, IQ_NE, x);
        const uint32_t k = step.load(std::memory_order_relaxed);
        const int64_t t1 = ggml_time_us();
        all(k + 1);
        const int64_t t2 = ggml_time_us();
        all(k + 2);
        us_in   += t1 - t0;
        us_gu   += t2 - t1;
        us_down += ggml_time_us() - t2;
        n_layers++;
        n_shares += n;
    }
    IQK void read(float * v) const { // 4 units at a time
        const __m256i lo = _mm256_set1_epi32(0xFF), mask = _mm256_set1_epi64x((long long) 0xFFFFFF00FFFFFFFFull), want = _mm256_set1_epi32((int) tok);
        for (int i = 0; i < IQ_NE/16; i++) {
            __m256i u;
            for (;;) {
                u = _mm256_load_si256((const __m256i *) (a.x + 8*i));
                if ((_mm256_movemask_epi8(_mm256_cmpeq_epi32(_mm256_and_si256(u, lo), want)) & 0xF0F0F0F0) == (int) 0xF0F0F0F0) {
                    break;
                }
                _mm_pause();
            }
            u = _mm256_and_si256(u, mask);
            alignas(32) int32_t b[8];
            _mm256_store_si256((__m256i *) b, u);
            for (int k = 0; k < 4; k++) {
                float d;
                memcpy(&d, b + 2*k + 1, 4);
                _mm_store_ps(v + 16*i + 4*k, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_cvtsi32_si128(b[2*k]))), _mm_set1_ps(d)));
            }
        }
    }
    void lead() {
        pin(0);
        uint32_t cur = 0; // the last launch that is done with
        for (;;) {
            uint32_t s;
            int64_t  t0 = ggml_time_us();
            for (int spins = 1; (s = seq.load(std::memory_order_acquire)) == cur; spins++) {
                _mm_pause();
                if ((spins & 1023) == 0) {
                    if (quit.load()) {
                        return;
                    }
                    if (ggml_time_us() - t0 > 20000) {
                        std::unique_lock<std::mutex> lock(mu);
                        sleep(lock, cur);
                        t0 = ggml_time_us();
                    }
                }
            }
            int at = 0;
            while (over.load(std::memory_order_acquire) != s) { // whichever layer asks next
                for (int il = at; il < n_layer; il++) {
                    if ((((volatile uint32_t *) a.req)[(size_t) il*16 + 1] & 0xFF) == ds1_host::token(s, il)) {
                        serve(il, s);
                        at = il + 1;
                        break;
                    }
                }
                _mm_pause();
            }
            memset(a.clear, 0, a.n_clear);
            cur = s;
            clean.store(true, std::memory_order_release);
        }
    }
};

struct ds1_host::impl {
    std::vector<std::unique_ptr<dh_team>> team;
};

bool ds1_host::supported() {
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c") && __builtin_cpu_supports("bmi2") && __builtin_cpu_supports("pclmul");
}

ds1_host::ds1_host(const int n_layer, const ds1_host_area * areas) : p(new impl) {
    iqk_init();
    for (int j = 0; j < DS1_NODES; j++) {
        std::vector<int> c = dh_cores(areas[j].node);
        GGML_ASSERT(!c.empty());
        p->team.push_back(std::make_unique<dh_team>(j, areas, n_layer, std::move(c)));
    }
}

ds1_host::~ds1_host() = default;

void ds1_host::layer(const int node, const int il, const ds1_host_layer & l) {
    p->team[node]->layers[il] = l;
}

void ds1_host::split(const uint8_t * n) {
    for (auto & t : p->team) {
        memcpy(t->cpu, n, sizeof(t->cpu));
    }
}

void ds1_host::start(const uint32_t seq) {
    for (auto & t : p->team) {
        while (!t->clean.load(std::memory_order_acquire)) {
            _mm_pause();
        }
        t->clean.store(false, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lock(t->mu);
            t->seq.store(seq, std::memory_order_release);
        }
        t->cv.notify_all();
    }
}

void ds1_host::finish() {
    for (auto & t : p->team) {
        t->over.store(t->seq.load(std::memory_order_relaxed), std::memory_order_release);
    }
}
