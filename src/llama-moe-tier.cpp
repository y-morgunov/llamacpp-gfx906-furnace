#include "llama-moe-tier.h"

#include "llama-tensor-as.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-model.h"

#include "../ggml/src/ggml-cuda/gcn-tier.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <thread>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

static double tier_env(const char * name, double def) {
    const char * v = getenv(name);
    return v != nullptr && *v != '\0' ? atof(v) : def;
}

bool llama_moe_tier::wanted() {
    const char * v = getenv("LLAMA_MOE_TIER");
    return v != nullptr && *v != '\0' && strcmp(v, "0") != 0;
}

struct llama_moe_tier::impl {
    const ggml_moe_tier_iface * f = nullptr;
    std::vector<ggml_backend_t> backends;
    std::vector<int>            home;   // by layer: card, -1: not here
    std::vector<bool> shared; // by layer
    int                         min_blind = 0;

    // memory of the experts that are not on a card
    uint8_t * base = nullptr;
    size_t    size = 0;
    std::vector<void *> pinned;
    void (*unpin)(void *) = nullptr;

    ~impl() {
        if (f != nullptr) {
            f->free();
        }
#if defined(__linux__)
        for (void * p : pinned) {
            unpin(p);
        }
        if (base != nullptr) {
            munmap(base, size);
        }
#endif
    }

    static int node_of(ggml_backend_t backend) {
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(ggml_backend_get_device(backend), &props);
        int node = -1;
        if (props.device_id != nullptr) {
            std::ifstream(format("/sys/bus/pci/devices/%s/numa_node", props.device_id)) >> node;
        }
        return node;
    }

    static std::vector<std::vector<double>> read_counts(size_t n_layer) {
        std::vector<std::vector<double>> res(n_layer);
        const char * path = getenv("LLAMA_MOE_TIER_COUNTS");
        if (path == nullptr) {
            return res;
        }
        std::ifstream in(path);
        std::string line;
        while (std::getline(in, line)) {
            std::stringstream ss(line);
            size_t il;
            double x;
            if (ss >> il && il < n_layer) {
                res[il].clear();
                while (ss >> x) {
                    res[il].push_back(x);
                }
            }
        }
        return res;
    }

    // pages of [at, at + n) come from a memory node
    void bind(size_t at, size_t n, int node) {
#if defined(__linux__) && defined(SYS_mbind)
        if (node >= 0 && n > 0) {
            const unsigned long mask = 1ul << node;
            if (syscall(SYS_mbind, base + at, n, 2 /* MPOL_BIND */, &mask, 64ul, 0u) != 0) {
                LLAMA_LOG_WARN("%s: mbind failed: %s\n", __func__, strerror(errno));
            }
        }
#else
        GGML_UNUSED(at); GGML_UNUSED(n); GGML_UNUSED(node);
#endif
    }

    impl(const llama_model & model, const std::vector<ggml_backend_t> & be, int n_ubatch) {
#if !defined(__linux__)
        throw std::runtime_error("LLAMA_MOE_TIER is not supported here");
#else
        const int64_t t0 = ggml_time_us();
        backends = be;
        if (backends.empty() || backends.size() > MOE_TIER_CARDS) {
            throw std::runtime_error("LLAMA_MOE_TIER: one to four cards");
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backends[0]));
        auto get = (const ggml_moe_tier_iface * (*)()) ggml_backend_reg_get_proc_address(reg, "ggml_backend_moe_tier");
        auto pin = (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_register_host_buffer");
        unpin    = (void (*)(void *))         ggml_backend_reg_get_proc_address(reg, "ggml_backend_unregister_host_buffer");
        if (get == nullptr || pin == nullptr || unpin == nullptr) {
            throw std::runtime_error("LLAMA_MOE_TIER: not supported by the backend");
        }
        const ggml_moe_tier_iface * api = get();

        ggml_moe_tier_setup s = {};
        int node[MOE_TIER_CARDS] = {};
        s.n_cards = (int) backends.size();
        std::stringstream ss(getenv("LLAMA_MOE_TIER"));
        std::string x;
        for (int k = 0; k < s.n_cards; ++k) {
            s.backend[k] = backends[k];
            node[k]      = std::max(0, node_of(backends[k]));
            if (std::getline(ss, x, ',')) {
                s.arena[k] = (size_t) (atof(x.c_str())*1024*1024);
            } else {
                s.arena[k] = s.arena[k - 1];
            }
        }
        // the cards of the first memory node get one part of an expert, the others the other one
        const bool one = std::all_of(node, node + s.n_cards, [&](int n) { return n == node[0]; });
        int side_node[MOE_TIER_SIDES] = { node[0], node[0] };
        for (int k = 0; k < s.n_cards; ++k) {
            s.side[k] = one ? k % 2 : node[k] != node[0];
            if (s.side[k] == 1) {
                side_node[1] = node[k];
            }
        }
        s.ring      = (size_t) (tier_env("LLAMA_MOE_TIER_RING", 1600)*1024*1024);
        s.part      = (size_t) (tier_env("LLAMA_MOE_TIER_PART",  400)*1024*1024);
        s.n_tokens  = n_ubatch;
        s.n_window  = std::min((int) tier_env("LLAMA_MOE_TIER_WINDOW", 6144), std::max(64, GGML_PAD(n_ubatch*6, 64))); // 6 experts of a token
        s.min_blind = min_blind = (int) tier_env("LLAMA_MOE_TIER_BLIND", 1024);
        s.n_layer   = (int) model.layers.size();
        if (!api->init(&s)) {
            throw std::runtime_error("LLAMA_MOE_TIER: no memory on the cards");
        }
        f = api;

        const int n_expert = (int) model.hparams.n_expert;
        if (n_expert != MOE_TIER_EXPERTS) {
            throw std::runtime_error("LLAMA_MOE_TIER: this number of experts is not supported");
        }
        home.assign(model.layers.size(), -1);
        std::vector<ggml_moe_tier_layer> layers(model.layers.size());
        std::vector<std::vector<double>> counts = read_counts(model.layers.size());
        struct item { float gain; int16_t il, e; };
        std::vector<item> items;
        for (size_t il = 0; il < model.layers.size(); ++il) {
            const auto & l = model.layers[il];
            const ggml_tensor * g = l.ffn_gate_exps, * u = l.ffn_up_exps, * d = l.ffn_down_exps;
            if (g == nullptr || u == nullptr || d == nullptr || g->type != u->type || g->buffer == nullptr || !ggml_backend_buffer_is_host(g->buffer) ||
                    !ggml_backend_buffer_is_host(u->buffer) || !ggml_backend_buffer_is_host(d->buffer)) {
                continue;
            }
            ggml_moe_tier_layer & t = layers[il];
            t.gate_up = g->type;
            t.down    = d->type;
            t.size    = f->expert_size(g->type, d->type);
            t.limit   = model.hparams.swiglu_clamp_exp[il];
            if (t.size == 0 || t.size != g->nb[2] + u->nb[2] + d->nb[2]) {
                throw std::runtime_error(format("LLAMA_MOE_TIER: layer %zu has experts of another kind", il));
            }
            for (int k = 0; k < s.n_cards; ++k) {
                if (ggml_backend_get_device(backends[k]) == model.dev_layer(il)) {
                    home[il] = k;
                }
            }
            if (home[il] < 0) {
                throw std::runtime_error(format("LLAMA_MOE_TIER: layer %zu is not on a card", il));
            }
            if ((int) counts[il].size() != n_expert) {
                counts[il].assign(n_expert, 1.0);
            }
            const double sum = std::max(1e-9, std::accumulate(counts[il].begin(), counts[il].end(), 0.0));
            for (int e = 0; e < n_expert; ++e) {
                t.card[e] = -1;
                counts[il][e] /= sum;
                items.push_back({ (float) (counts[il][e]/t.size), (int16_t) il, (int16_t) e });
            }
        }
        if (items.empty()) {
            throw std::runtime_error("LLAMA_MOE_TIER: no layer has its experts in host memory");
        }

        // the most used experts for their size stay on the cards, those of a layer spread over them
        std::stable_sort(items.begin(), items.end(), [](const item & a, const item & b) { return a.gain > b.gain; });
        std::vector<size_t> used(s.n_cards, 0);
        std::vector<std::vector<double>> load(layers.size(), std::vector<double>(s.n_cards, 0.0));
        size_t n_shared = 0;
        for (size_t il = 0; il < layers.size(); ++il) {
            const auto & l = model.layers[il];
            const ggml_tensor * w[3] = { l.ffn_gate_shexp, l.ffn_up_shexp, l.ffn_down_shexp };
            if (home[il] < 0 || s.n_cards != MOE_TIER_CARDS || std::any_of(w, w + 3, [](const ggml_tensor * t) { return t == nullptr || t->buffer == nullptr || !ggml_backend_buffer_is_host(t->buffer); }) ||
                    w[0]->ne[1] != l.ffn_gate_exps->ne[1]) {
                continue;
            }
            std::vector<uint8_t> buf[3];
            const void * v[3];
            for (int i = 0; i < 3; ++i) {
                v[i] = llama_tensor_as(GGML_TYPE_Q8_0, w[i]->type, w[i]->data, w[i]->ne[0], w[i]->ne[1], buf[i]);
            }
            layers[il].shared_limit = model.hparams.swiglu_clamp_shexp[il];
            for (int k = 0; k < s.n_cards; ++k) {
                if (used[k] == 0) {
                    used[k] = 4096; // 0 means none
                }
                layers[il].shared[k] = used[k];
                f->shared_put(k, used[k], v[0], v[1], v[2]);
                used[k] += GGML_PAD(f->shared_size(), 4096);
            }
            n_shared++;
        }
        shared.assign(layers.size(), false);
        for (size_t il = 0; il < layers.size(); ++il) {
            shared[il] = layers[il].shared[0] != 0;
        }
        const size_t used_shared = std::accumulate(used.begin(), used.end(), (size_t) 0);
        double on_card = 0.0;
        size_t n_card = 0, rest = 0;
        for (const item & i : items) {
            ggml_moe_tier_layer & t = layers[i.il];
            int best = -1;
            for (int k = 0; k < s.n_cards; ++k) {
                if (used[k] + t.size <= s.room[k] && (best < 0 || load[i.il][k] < load[i.il][best])) {
                    best = k;
                }
            }
            if (best < 0) {
                rest += t.size;
                continue;
            }
            t.card[i.e] = (int8_t) best;
            t.at[i.e]   = used[best];
            used[best] += t.size;
            load[i.il][best] += counts[i.il][i.e];
            on_card += counts[i.il][i.e];
            n_card++;
        }
        LLAMA_LOG_INFO("%s: %zu of %zu experts stay on the cards (%.1f GiB, %.1f%% of the uses), %.1f GiB in host memory\n", __func__,
            n_card, items.size(), (std::accumulate(used.begin(), used.end(), (size_t) 0) - used_shared)/1024.0/1024.0/1024.0,
            100.0*on_card/std::count_if(home.begin(), home.end(), [](int h) { return h >= 0; }), rest/1024.0/1024.0/1024.0);

        // host memory: a part of each expert next to each half of the cards
        struct range { size_t at, n; int node; };
        std::vector<range> ranges, areas; // by side; by side and layer, a copy has to stay in one pinned area
        const size_t huge = (size_t) 2 << 20;
        std::vector<std::vector<size_t>> at[MOE_TIER_SIDES];
        for (int side = 0; side < MOE_TIER_SIDES; ++side) {
            const size_t first = size;
            at[side].assign(layers.size(), std::vector<size_t>(n_expert, 0));
            for (size_t il = 0; il < layers.size(); ++il) {
                const size_t a = size;
                for (int e = 0; e < n_expert && home[il] >= 0; ++e) {
                    if (layers[il].card[e] < 0) {
                        at[side][il][e] = size;
                        size += f->side_size(layers[il].gate_up, layers[il].down, e, side);
                    }
                }
                size = GGML_PAD(size, 4096);
                if (size > a) {
                    areas.push_back({ a, size - a, side_node[side] });
                }
            }
            size = GGML_PAD(size, huge);
            ranges.push_back({ first, size - first, side_node[side] });
        }
        const size_t marks = size;
        size += huge; // the key and a mark for each layer
        const char * path = getenv("LLAMA_MOE_TIER_STORE");
        uint64_t key = 1469598103934665603ull;
        auto mix = [&](uint64_t v) { key = (key ^ v)*1099511628211ull; };
        for (size_t il = 0; il < layers.size(); ++il) {
            for (int e = 0; e < n_expert && home[il] >= 0; ++e) {
                mix(at[0][il][e]*2 + (layers[il].card[e] >= 0));
                mix(at[1][il][e]);
            }
            if (home[il] >= 0) {
                uint64_t v[8];
                memcpy(v, model.layers[il].ffn_down_exps->data, sizeof(v));
                for (uint64_t w : v) {
                    mix(w);
                }
            }
        }
        const int fd = path != nullptr && *path != '\0' ? open(path, O_RDWR | O_CREAT, 0600) : memfd_create("moe-tier", 0);
        struct stat st = {};
        if (fd < 0 || fstat(fd, &st) != 0 || ((size_t) st.st_size != size && (ftruncate(fd, 0) != 0 || ftruncate(fd, size) != 0))) {
            throw std::runtime_error("LLAMA_MOE_TIER: cannot open the memory of the experts");
        }
        void * p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        if (p == MAP_FAILED) {
            throw std::runtime_error("LLAMA_MOE_TIER: cannot map the memory of the experts");
        }
        base = (uint8_t *) p;
        for (const range & r : ranges) {
            bind(r.at, r.n, r.node);
        }
        uint64_t * mark = (uint64_t *) (base + marks);
        if (mark[0] != key) {
#ifdef MADV_POPULATE_WRITE
            // in large pages while the memory is not yet in pieces: the links read small ones at two thirds of the speed
            madvise(base, size, MADV_HUGEPAGE);
            std::vector<std::thread> fill;
            for (const range & r : ranges) {
                fill.emplace_back([this, r]() { madvise(base + r.at, r.n, MADV_POPULATE_WRITE); });
            }
            for (auto & t : fill) {
                t.join();
            }
#endif
            memset(mark, 0, huge);
            mark[0] = key;
        }

        // LLAMA_MOE_TIER_DISK: the packed experts of the cards one after another, hard disks are slow to pick them from the model
        const char * disk_path = getenv("LLAMA_MOE_TIER_DISK");
        const int    disk      = disk_path != nullptr && *disk_path != '\0' ? open(disk_path, O_RDWR | O_CREAT, 0600) : -1;
        uint64_t     disk_key  = 0;
        bool         disk_good = disk >= 0;
        size_t       disk_at   = 4096;
        const bool   on_disk   = disk_good && pread(disk, &disk_key, sizeof(disk_key), 0) == (ssize_t) sizeof(disk_key) && disk_key == key;
        if (disk_good && !on_disk) {
            disk_good = ftruncate(disk, 0) == 0;
        }

        // read the layers one after another, all threads pack
        const unsigned n_threads = std::max(1u, std::thread::hardware_concurrency()/2);
        const size_t   n_stage   = 32;
        size_t stage_size = 0;
        for (const auto & t : layers) {
            stage_size = std::max(stage_size, t.size);
        }
        std::vector<uint8_t> stage(n_stage*stage_size);
        size_t n_read = 0;
        for (size_t il = 0; il < layers.size(); ++il) {
            if (home[il] < 0) {
                continue;
            }
            ggml_moe_tier_layer & t = layers[il];
            const ggml_tensor * w[3] = { model.layers[il].ffn_gate_exps, model.layers[il].ffn_up_exps, model.layers[il].ffn_down_exps };
            const bool ready = mark[1 + il] == key;
            std::vector<int> todo;
            for (int e = 0; e < n_expert; ++e) {
                if (!ready || (t.card[e] >= 0 && !on_disk)) {
                    todo.push_back(e);
                }
            }
            for (const ggml_tensor * v : w) {
                const uintptr_t a = (uintptr_t) v->data & ~(uintptr_t) 4095;
                madvise((void *) a, (uintptr_t) v->data + ggml_nbytes(v) - a, ready ? MADV_RANDOM : MADV_SEQUENTIAL);
            }
            for (const ggml_tensor * v : w) { // one thread reads, hard disks like it better
                for (size_t i = 0; i < todo.size(); ++i) {
                    const uintptr_t a = (uintptr_t) v->data + todo[i]*v->nb[2];
                    if (ready) {
                        madvise((void *) (a & ~(uintptr_t) 4095), v->nb[2] + 4096, MADV_WILLNEED);
                    }
                    volatile uint8_t sink = 0;
                    for (size_t o = 0; o < v->nb[2]; o += 4096) {
                        sink = *(const volatile uint8_t *) (a + o);
                    }
                    GGML_UNUSED(sink);
                    n_read += v->nb[2];
                }
            }
            auto pack = [&](int e, uint8_t * dst) {
                f->pack(t.gate_up, t.down, (const uint8_t *) w[0]->data + e*w[0]->nb[2], (const uint8_t *) w[1]->data + e*w[1]->nb[2], (const uint8_t *) w[2]->data + e*w[2]->nb[2], dst);
            };
            auto run = [&](size_t n, const std::function<void(size_t)> & fn) {
                std::atomic<size_t> next{0};
                std::vector<std::thread> v;
                for (unsigned i = 0; i < std::min<size_t>(n_threads, n); ++i) {
                    v.emplace_back([&]() {
                        for (size_t j; (j = next.fetch_add(1)) < n; ) {
                            fn(j);
                        }
                    });
                }
                for (auto & h : v) {
                    h.join();
                }
            };
            std::vector<int> stay, away;
            for (int e : todo) {
                if (t.card[e] < 0) {
                    away.push_back(e);
                }
            }
            for (int e = 0; e < n_expert; ++e) {
                if (t.card[e] >= 0) {
                    stay.push_back(e);
                }
            }
            run(away.size(), [&](size_t j) {
                static thread_local std::vector<uint8_t> whole;
                whole.resize(t.size);
                const int e = away[j];
                pack(e, whole.data());
                const size_t n = f->side_size(t.gate_up, t.down, e, 0);
                memcpy(base + at[0][il][e], whole.data(), n);
                memcpy(base + at[1][il][e], whole.data() + n, t.size - n);
            });
            for (size_t j = 0; j < stay.size(); j += n_stage) {
                const size_t n = std::min(n_stage, stay.size() - j);
                if (on_disk) {
                    for (size_t i = 0; i < n; ++i, disk_at += t.size) {
                        if (pread(disk, stage.data() + i*stage_size, t.size, disk_at) != (ssize_t) t.size) {
                            throw std::runtime_error("LLAMA_MOE_TIER_DISK: the file is too short, remove it");
                        }
                        posix_fadvise(disk, disk_at, t.size, POSIX_FADV_DONTNEED);
                    }
                } else {
                    run(n, [&](size_t i) { pack(stay[j + i], stage.data() + i*stage_size); });
                    for (size_t i = 0; i < n && disk_good; ++i, disk_at += t.size) {
                        disk_good = pwrite(disk, stage.data() + i*stage_size, t.size, disk_at) == (ssize_t) t.size;
                    }
                }
                for (size_t i = 0; i < n; ++i) {
                    f->put(t.card[stay[j + i]], t.at[stay[j + i]], stage.data() + i*stage_size, t.size);
                }
            }
            mark[1 + il] = key;
            for (const ggml_tensor * v : w) {
                const uintptr_t a = ((uintptr_t) v->data + 4095) & ~(uintptr_t) 4095, b = ((uintptr_t) v->data + ggml_nbytes(v)) & ~(uintptr_t) 4095;
                madvise((void *) a, b - a, MADV_DONTNEED);
            }
            for (int e = 0; e < n_expert; ++e) {
                for (int side = 0; side < MOE_TIER_SIDES; ++side) {
                    t.host[side][e] = t.card[e] >= 0 ? nullptr : base + at[side][il][e];
                }
            }
        }
        if (disk >= 0) {
            if (disk_good && !on_disk && fdatasync(disk) == 0 && pwrite(disk, &key, sizeof(key), 0) != (ssize_t) sizeof(key)) {
                LLAMA_LOG_WARN("%s: LLAMA_MOE_TIER_DISK: %s\n", __func__, strerror(errno));
            }
            close(disk);
        }
        for (const range & r : areas) {
            if (!pin(base + r.at, r.n)) {
                throw std::runtime_error(format("LLAMA_MOE_TIER: cannot pin the experts at %.1f GiB, GGML_CUDA_REGISTER_HOST=1 is needed", r.at/1024.0/1024.0/1024.0));
            }
            pinned.push_back(base + r.at);
        }
        for (size_t il = 0; il < layers.size(); ++il) {
            if (home[il] >= 0) {
                f->layer((int) il, &layers[il]);
            }
        }
        f->ready();
        LLAMA_LOG_INFO("%s: %.1f GiB read from the model, ready in %.1f s\n", __func__, n_read/1024.0/1024.0/1024.0, (ggml_time_us() - t0)/1e6);
#endif
    }
};

llama_moe_tier::llama_moe_tier(const llama_model & model, const std::vector<ggml_backend_t> & backends, int n_ubatch) :
    pimpl(new impl(model, backends, n_ubatch)) {
}

llama_moe_tier::~llama_moe_tier() {
    int64_t hit = 0, miss = 0, sent = 0;
    pimpl->f->counts(&hit, &miss, &sent);
    LLAMA_LOG_INFO("llama_moe_tier: small batches: %lld uses on the cards, %lld not (%.1f%% there); %lld experts sent\n",
        (long long) hit, (long long) miss, 100.0*hit/std::max<int64_t>(1, hit + miss), (long long) sent);
}

ggml_tensor * llama_moe_tier::build(const llm_graph_context & g, int il, ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * weights) const {
    if (il < 0 || il >= (int) pimpl->home.size() || pimpl->home[il] < 0) {
        return nullptr;
    }
    ggml_tensor * args[3] = { cur, ids, weights };
    ggml_tensor * res = ggml_custom_4d(g.ctx0, GGML_TYPE_F32, cur->ne[0], cur->ne[1], 1, 1, args, 3, nullptr, 1, const_cast<char *>("ggml_internal_moe_tier"));
    res->op_params[GGML_INTERNAL_OP_PARAMS] = il;
    ggml_backend_sched_set_tensor_backend(g.sched, res, pimpl->backends[pimpl->home[il]]);
    return res;
}

bool llama_moe_tier::has_shared(int il) const {
    return il >= 0 && il < (int) pimpl->shared.size() && pimpl->shared[il];
}

void llama_moe_tier::more(int64_t n_tokens) const {
    pimpl->f->more(n_tokens >= pimpl->min_blind ? 1 : 0);
}
