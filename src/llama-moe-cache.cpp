#include "llama-moe-cache.h"
#include "llama-moe-host.h"
#include "ggml-cuda.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#elif defined(__APPLE__)
#include <fcntl.h>
#include <mach/mach.h>
#include <unistd.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#endif

namespace {

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens
    static constexpr float slow_tokens   = 16384.0f;
    static constexpr int   n_decay  = 8192; // the decay of a CRF is 0 for the device from this many tokens on

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty
    std::vector<int32_t>   n_cached; // [n_layer] slots of a layer
    int32_t min_cached = 0;          // a layer with this many keeps them from the others

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)
    std::vector<float>   fast;     // [n_layer*n_expert] uses per token as of last_use, for the tokens that one launch computes
    std::vector<float>   slow;     // [n_layer*n_expert] uses per token over the last thousands of tokens

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        n_cached.assign(n_layer, 0);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        fast.assign((size_t) n_layer*n_expert, 0.0f);
        slow.assign((size_t) n_layer*n_expert, 0.0f);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
    }

    // room for the slots of the upload zone, see resize()
    void reserve(int32_t n) {
        key_of.resize(n, -1);
        prev.resize(n, -1);
        next.resize(n, -1);
        list_of.resize(n, 0);
        empty = n;
    }

    // small batches use the upload zone of the large ones as cache: its slots come as unused ones, and leave with what they hold
    void resize(int32_t n) {
        for (int32_t s = n_slots; s < n; ++s) {
            prev[s]    = -1;
            next[s]    = head[0];
            list_of[s] = 0;
            if (head[0] >= 0) {
                prev[head[0]] = s;
            } else {
                tail[0] = s;
            }
            head[0] = s;
        }
        for (int32_t s = n; s < n_slots; ++s) {
            const int32_t key = key_of[s];
            if (key >= 0) {
                slot_map[key_layer(key)][key_expert(key)] = empty;
                n_cached[key_layer(key)]--;
                key_of[s] = -1;
                n_filled--;
            }
            const int c = list_of[s];
            (prev[s] >= 0 ? next[prev[s]] : head[c]) = next[s];
            (next[s] >= 0 ? prev[next[s]] : tail[c]) = prev[s];
        }
        n_slots = n;
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a CRF >= 1, as after use(): log2 is >= 0 and the cast is the floor
    static int class_of_crf(float x) {
        return std::min(n_class - 1, (int) std::log2(x));
    }

    int class_of(int32_t key) const {
        return class_of_crf(crf[key]);
    }

    // the decay of a CRF after d tokens
    static float decay(int64_t d) {
        return std::exp2(-d/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    // fma rounds the same on the host and on the device, a separate multiply and add may or may not be contracted
    void use(int32_t il, int32_t key) {
        fast[key] = rate(key) + (1.0f - fast_decay(1));
        slow[key] += 1.0f/slow_tokens;
        crf[key]      = std::fma(crf[key], decay(clock[il] - last_use[key]), 1.0f);
        last_use[key] = clock[il];
    }

    // a short half-life has the fewest misses in recorded answers, see one_plan()
    static float fast_decay(int64_t d) {
        static const std::vector<float> t = [] { std::vector<float> r(1024); for (size_t i = 0; i < r.size(); ++i) { r[i] = std::exp2(-(float) i/40.0f); } return r; }();
        return d < (int64_t) t.size() ? t[d] : 0.0f;
    }
    float rate(int32_t key) const {
        return last_use[key] < 0 ? 0.0f : fast[key]*fast_decay(clock[key_layer(key)] - last_use[key]);
    }
    // n uses in a batch of n_tokens
    void use_batch(int32_t il, int32_t key, int32_t n, size_t n_tokens) {
        const float old = last_use[key] < 0 ? 0.0f : crf[key]*decay(clock[il] - last_use[key]);
        crf[key]      = std::max(1.0f, 0.5f*old + 0.5f*n*(1.0f/(1.0f - decay(1))/n_tokens));
        fast[key]     = std::max(1.0f - fast_decay(1), 0.5f*rate(key) + 0.5f*n/n_tokens);
        last_use[key] = clock[il];
    }

    // decay() for d < n_decay, then the least CRF of each class: the device reads them, its exp2 and log2 round differently
    static std::vector<float> device_tables() {
        std::vector<float> res(n_decay + n_class);
        for (int d = 0; d < n_decay; ++d) {
            res[d] = decay(d);
        }
        // log2 rounds up to c for some CRF below 2^c, so search for the least CRF of class c among the floats in [1, 2^n_class]
        auto bits  = [](float x)    { uint32_t u; memcpy(&u, &x, sizeof(u)); return u; };
        auto value = [](uint32_t u) { float x;    memcpy(&x, &u, sizeof(x)); return x; };
        res[n_decay] = 0.0f;
        for (int c = 1; c < n_class; ++c) {
            uint32_t lo = bits(1.0f); // class < c
            uint32_t hi = bits(std::ldexp(1.0f, n_class)); // class >= c
            while (hi - lo > 1) {
                const uint32_t mid = lo + (hi - lo)/2;
                (class_of_crf(value(mid)) >= c ? hi : lo) = mid;
            }
            res[n_decay + c] = value(hi);
        }
        GGML_ASSERT(std::fma(std::ldexp(1.0f, n_class), decay(n_decay), 1.0f) == 1.0f);
        return res;
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            const int32_t key = key_of[s];
            if (!is_selected(il, key) && (key < 0 || key_layer(key) == il || n_cached[key_layer(key)] > min_cached)) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0 && min_cached > 0) { // every other layer is at its least
            moe_cache_lru & self = const_cast<moe_cache_lru &>(*this);
            const int32_t least = min_cached;
            self.min_cached = 0;
            res = victim(il);
            self.min_cached = least;
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
                n_cached[key_layer(key_of[s])]--;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            n_cached[il]++;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        return true;
    }
};

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

// memory the page cache of the model files can use: MemAvailable, or less under a cgroup memory limit, 0 if unknown
static size_t llama_moe_cache_mem_available() {
#if defined(__linux__)
    size_t avail = 0;
    {
        std::ifstream f("/proc/meminfo");
        std::string key;
        size_t kib;
        std::string unit;
        while (f >> key >> kib) {
            std::getline(f, unit);
            if (key == "MemAvailable:") {
                avail = kib*1024;
                break;
            }
        }
    }
    std::string cg;
    {
        std::ifstream f("/proc/self/cgroup");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("0::", 0) == 0) {
                cg = line.substr(3);
            }
        }
    }
    auto read_file = [](const std::string & path) {
        std::ifstream f(path);
        std::stringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    // the limits of the cgroup and of its parents, the file pages charged to them can be reclaimed
    while (!cg.empty()) {
        const std::string dir = "/sys/fs/cgroup" + cg;
        const std::string max = read_file(dir + "/memory.max");
        if (!max.empty() && max.rfind("max", 0) != 0) {
            const size_t limit   = std::strtoull(max.c_str(), nullptr, 10);
            const size_t current = std::strtoull(read_file(dir + "/memory.current").c_str(), nullptr, 10);
            size_t file = 0;
            std::istringstream stat(read_file(dir + "/memory.stat"));
            std::string key;
            size_t val;
            while (stat >> key >> val) {
                if (key == "file") {
                    file = val;
                    break;
                }
            }
            const size_t used     = current > file ? current - file : 0;
            const size_t cg_avail = limit > used ? limit - used : 0;
            avail = avail == 0 ? cg_avail : std::min(avail, cg_avail);
        }
        const size_t pos = cg.find_last_of('/');
        cg = pos == std::string::npos || pos == 0 ? "" : cg.substr(0, pos);
    }
    return avail;
#elif defined(__APPLE__)
    // free pages, plus the file pages and purgeable pages that can be reclaimed
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vm, &count) != KERN_SUCCESS) {
        return 0;
    }
    const size_t pages = (size_t) vm.free_count + vm.speculative_count + vm.external_page_count + vm.purgeable_count;
    return pages*(size_t) sysconf(_SC_PAGESIZE);
#elif defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    return GlobalMemoryStatusEx(&st) ? (size_t) st.ullAvailPhys : 0;
#else
    return 0;
#endif
}

// reads host experts from the mmap'd model files with O_DIRECT into a ring of pinned slots, and uploads each slot as soon as its read is done
// when the model does not fit in RAM, an upload from mmap reads the missing pages one fault at a time, and faults from more threads wait on the page cache lock of the file
struct moe_cache_reader {
    struct range {
        ggml_tensor   * dst;
        size_t          offs; // in dst
        const uint8_t * src;  // in a mapping
        size_t          size;
    };

    static constexpr int32_t n_threads = 8;
    static constexpr size_t  slot_size = 2ull*1024*1024; // per read
    static constexpr int32_t n_slots   = 4*n_threads;    // per device, so that the reads run ahead of the uploads

#ifdef _WIN32
    using native_file = HANDLE; // opened for overlapped I/O, so that the reads of the threads run concurrently
#else
    using native_file = int;
#endif

    struct file {
        const uint8_t * addr;
        size_t size;
        size_t align;
        std::unique_ptr<llama_file> f;
        native_file fd;
    };

    // a read into a slot and the upload from it
    struct piece {
        native_file     fd;
        size_t          offs;   // aligned
        size_t          size;   // aligned
        size_t          n_need; // bytes that must be read, less than size at the end of the file
        size_t          align;
        uint8_t       * buf;    // the slot, nullptr if the piece is uploaded from src
        ggml_tensor   * dst;
        size_t          dst_offs;
        const uint8_t * src;
        size_t          skew;   // of src in buf
        size_t          n;      // bytes uploaded
    };

    struct slot {
        uint8_t            * data;
        ggml_backend_event_t event; // recorded after the upload from the slot, nullptr if the device has no events
        bool                 busy;
    };

    struct stage {
        ggml_backend_buffer_ptr buf;
        std::vector<slot> slots;
        size_t next = 0; // slot of the next piece
    };

    std::vector<file> files;
    std::unordered_map<ggml_backend_t, stage> stages;
    bool   ok    = true; // false after a failed read, then the uploads read through mmap
    size_t bytes = 0;    // read with direct I/O

    // the workers read pieces[n_taken, n_ready), the calling thread uploads them in order
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<piece>   pieces;
    std::vector<uint8_t> state; // of each piece: 0 = pending, 1 = read, 2 = failed
    size_t n_ready = 0;
    size_t n_taken = 0;
    bool   stop    = false;

    moe_cache_reader(const llama_model & model, const std::vector<ggml_backend_t> & backends) {
#if defined(__linux__) || defined(_WIN32) || defined(__APPLE__)
        size_t align_max = 1;
        for (const auto & m : model.get_mappings()) {
#if defined(__APPLE__)
            // no O_DIRECT: F_NOCACHE skips the page cache, the reads stay page aligned
            auto f = std::make_unique<llama_file>(m.path.c_str(), "rb", false);
            const size_t align  = (size_t) sysconf(_SC_PAGESIZE);
            const bool   direct = fcntl(f->file_id(), F_NOCACHE, 1) != -1;
#else
            auto f = std::make_unique<llama_file>(m.path.c_str(), "rb", true);
            const size_t align  = f->read_alignment();
            const bool   direct = f->has_direct_io();
#endif
            if (!direct || f->size() != m.size || align == 0 || (align & (align - 1)) != 0 || align > slot_size) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#ifdef _WIN32
            const HANDLE fd = ReOpenFile((HANDLE) _get_osfhandle(f->file_id()), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED);
            if (fd == INVALID_HANDLE_VALUE) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#else
            const int fd = f->file_id();
#endif
            align_max = std::max(align_max, align);
            files.push_back({ (const uint8_t *) m.addr, m.size, align, std::move(f), fd });
        }
        if (files.empty()) {
            LLAMA_LOG_WARN("%s: the experts are not mmap'd from the model files, direct I/O is not used\n", __func__);
            return;
        }
        for (ggml_backend_t backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
            size_t pad = 0;
#if defined(__APPLE__)
            // unified memory: no pinned host buffer type, the device reads a CPU buffer directly
            if (buft == nullptr) {
                buft = ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
                pad  = align_max;
            }
#endif
            ggml_backend_buffer_ptr buf(buft ? ggml_backend_buft_alloc_buffer(buft, n_slots*slot_size + pad) : nullptr);
            uint8_t * base = buf ? (uint8_t *) ggml_backend_buffer_get_base(buf.get()) : nullptr;
            if (base != nullptr && pad > 0) {
                base = (uint8_t *) GGML_PAD((uintptr_t) base, align_max);
            }
            if (base == nullptr || (uintptr_t) base % align_max != 0) {
                LLAMA_LOG_WARN("%s: no pinned buffer for %s, its experts are read through mmap\n", __func__, ggml_backend_name(backend));
                continue;
            }
            stage & st = stages[backend];
            st.buf = std::move(buf);
            for (int32_t i = 0; i < n_slots; ++i) {
                st.slots.push_back({ base + i*slot_size, ggml_backend_event_new(dev), false });
            }
        }
        for (int32_t i = 0; i < n_threads; ++i) {
            workers.emplace_back([this] { worker(); });
        }
        LLAMA_LOG_INFO("%s: reading the uploaded experts with direct I/O, %d threads, %d pinned slots of %zu MiB per device\n", __func__, n_threads, n_slots, slot_size/1024/1024);
#else
        GGML_UNUSED(model);
        GGML_UNUSED(backends);
        GGML_UNUSED(n_slots);
        LLAMA_LOG_WARN("%s: direct I/O is not supported on this platform, the experts are read through mmap\n", __func__);
#endif
    }

    ~moe_cache_reader() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : workers) {
            t.join();
        }
        // the backends may already be freed, the events belong to the devices
        for (auto & [backend, st] : stages) {
            for (slot & s : st.slots) {
                if (s.event) {
                    if (s.busy) {
                        ggml_backend_event_synchronize(s.event);
                    }
                    ggml_backend_event_free(s.event);
                }
            }
        }
#ifdef _WIN32
        for (const file & f : files) {
            CloseHandle(f.fd);
        }
#endif
    }

    const file * find(const uint8_t * p, size_t size) const {
        for (const file & f : files) {
            if (p >= f.addr && p + size <= f.addr + f.size) {
                return &f;
            }
        }
        return nullptr;
    }

    // a short read continues at an aligned offset
    static bool read_piece(const piece & p) {
#if defined(__linux__) || defined(_WIN32) || defined(__APPLE__)
        size_t done = 0;
        while (done < p.n_need) {
#ifdef _WIN32
            const uint64_t offs = p.offs + done;
            OVERLAPPED ov = {};
            ov.Offset     = (DWORD) offs;
            ov.OffsetHigh = (DWORD) (offs >> 32);
            ov.hEvent     = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (ov.hEvent == nullptr) {
                return false;
            }
            DWORD n = 0;
            const bool res = (ReadFile(p.fd, p.buf + done, (DWORD) (p.size - done), nullptr, &ov) || GetLastError() == ERROR_IO_PENDING) &&
                GetOverlappedResult(p.fd, &ov, &n, TRUE);
            CloseHandle(ov.hEvent);
            if (!res || n == 0) {
                return false;
            }
#else
            const ssize_t n = pread(p.fd, p.buf + done, p.size - done, (off_t) (p.offs + done));
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                return false;
            }
#endif
            if (done + (size_t) n >= p.n_need) {
                break;
            }
            const size_t next = (done + (size_t) n) & ~(p.align - 1);
            if (next <= done) {
                return false;
            }
            done = next;
        }
        return true;
#else
        GGML_UNUSED(p);
        return false;
#endif
    }

    void worker() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            cv_work.wait(lock, [this] { return stop || n_taken < n_ready; });
            if (stop) {
                return;
            }
            const size_t i = n_taken++;
            const piece p = pieces[i];
            lock.unlock();
            const bool res = read_piece(p);
            lock.lock();
            state[i] = res ? 1 : 2;
            cv_done.notify_all();
        }
    }

    // the ranges outside of the mappings with direct I/O are uploaded from their source
    void upload(ggml_backend_t backend, const std::vector<range> & ranges) {
        const auto it = stages.find(backend);
        if (!ok || it == stages.end()) {
            for (const range & r : ranges) {
                ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
            }
            return;
        }
        stage & st = it->second;

        // the workers are idle between uploads
        pieces.clear();
        for (const range & r : ranges) {
            const file * f = find(r.src, r.size);
            if (f == nullptr) {
                ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
                continue;
            }
            for (size_t done = 0; done < r.size; ) {
                const size_t offs   = (r.src - f->addr) + done;
                const size_t skew   = offs & (f->align - 1);
                const size_t n      = std::min(r.size - done, slot_size - skew);
                const size_t n_read = GGML_PAD(skew + n, f->align);
                const size_t start  = offs - skew;
                pieces.push_back({ f->fd, start, n_read, std::min(n_read, f->size - start), f->align, nullptr, r.dst, r.offs + done, r.src + done, skew, n });
                done += n;
            }
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            state.assign(pieces.size(), 0);
            n_ready = 0;
            n_taken = 0;
        }

        // keep up to n_slots reads in flight, a slot is reused once the upload from it is done
        size_t n_disp = 0;
        for (size_t i = 0; i < pieces.size(); ++i) {
            while (ok && n_disp < pieces.size() && n_disp < i + st.slots.size()) {
                slot & s = st.slots[(st.next + n_disp) % st.slots.size()];
                if (s.busy) {
                    if (s.event) {
                        ggml_backend_event_synchronize(s.event);
                    } else {
                        ggml_backend_synchronize(backend);
                    }
                    s.busy = false;
                }
                pieces[n_disp].buf = s.data;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    n_ready = ++n_disp;
                }
                cv_work.notify_one();
            }

            const piece & p = pieces[i];
            if (p.buf != nullptr) {
                std::unique_lock<std::mutex> lock(mutex);
                cv_done.wait(lock, [&] { return state[i] != 0; });
                if (state[i] == 2 && ok) {
                    LLAMA_LOG_WARN("%s: direct I/O read failed, reading the experts through mmap from now on\n", __func__);
                    ok = false;
                }
            }
            if (p.buf != nullptr && state[i] == 1) {
                ggml_backend_tensor_set_async(backend, p.dst, p.buf + p.skew, p.dst_offs, p.n);
                slot & s = st.slots[(st.next + i) % st.slots.size()];
                if (s.event) {
                    ggml_backend_event_record(s.event, backend);
                }
                s.busy = true;
                bytes += p.n;
            } else {
                ggml_backend_tensor_set_async(backend, p.dst, p.src, p.dst_offs, p.n);
            }
        }

        st.next = (st.next + n_disp) % st.slots.size();
    }
};

// process-wide ref-counted host-buffer registrations owned by each MoE cache context
// cudaHostRegister is process-global and not ref-counted, so concurrent contexts sharing a model share entries here
struct moe_cache_pins {
    struct entry {
        size_t size;
        size_t refs;
        void (*unpin)(void *);
    };

    struct table_t {
        std::mutex mutex;
        std::map<std::pair<ggml_backend_reg_t, void *>, entry> entries;
        size_t total_bytes = 0;
    };

    static table_t & table() {
        static table_t t;
        return t;
    }

    std::vector<std::pair<ggml_backend_reg_t, void *>> handles;
    std::unordered_set<const void *> ptrs;

    moe_cache_pins() = default;
    moe_cache_pins(const moe_cache_pins &) = delete;
    moe_cache_pins & operator=(const moe_cache_pins &) = delete;

    ~moe_cache_pins() {
        if (handles.empty()) {
            return;
        }
        table_t & t = table();
        std::lock_guard<std::mutex> lock(t.mutex);
        for (const auto & key : handles) {
            const auto it = t.entries.find(key);
            if (it != t.entries.end() && --it->second.refs == 0) {
                it->second.unpin(key.second);
                t.total_bytes -= it->second.size;
                t.entries.erase(it);
            }
        }
    }

    bool has(const ggml_tensor * t) const {
        return !ptrs.empty() && t != nullptr && ptrs.count(t->data) > 0;
    }

    bool empty() const {
        return ptrs.empty();
    }

    // with -lm auto (unless --no-host), page-lock the mmap'd data of these weights in place for faster uploads, up to half of the RAM minus 4 GiB (divided among GPUs on Windows)
    // returns the bytes newly pinned by this call
    size_t pin(const llama_model & model, ggml_backend_reg_t reg, const std::vector<const ggml_tensor *> & weights, const std::vector<llama_model::mapping> & mappings) {
        // -lm mmap and --no-host keep the weights pageable
        if (model.load_mode() != LLAMA_LOAD_MODE_AUTO || model.no_host() || mappings.empty()) {
            return 0;
        }

        auto * pin_fn   = (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_register_host_buffer");
        auto * unpin_fn = (void (*)(void *))         ggml_backend_reg_get_proc_address(reg, "ggml_backend_unregister_host_buffer");
        if (pin_fn == nullptr || unpin_fn == nullptr) {
            return 0;
        }

        table_t & tab = table();
        std::lock_guard<std::mutex> lock(tab.mutex);

        // reuse ranges already pinned by another context, collect unpinned weights in the file mappings
        std::map<void *, size_t> ranges;
        size_t n_bytes = 0;
        for (const ggml_tensor * t : weights) {
            if (!t->data || ptrs.count(t->data)) {
                continue;
            }
            const auto key = std::make_pair(reg, t->data);
            const auto it  = tab.entries.find(key);
            if (it != tab.entries.end()) {
                it->second.refs++;
                handles.push_back(key);
                ptrs.insert(t->data);
                continue;
            }
            const size_t size = ggml_nbytes(t);
            if (size == 0) {
                continue;
            }
            const uintptr_t ptr = (uintptr_t) t->data;
            for (const auto & m : mappings) {
                const uintptr_t base = (uintptr_t) m.addr;
                if (ptr >= base && ptr + size <= base + m.size) {
                    if (ranges.emplace(t->data, size).second) {
                        n_bytes += size;
                    }
                    break;
                }
            }
        }
        if (ranges.empty()) {
            return 0;
        }

        // pinned pages cannot be evicted, so pin at most half of the RAM and leave 4 GiB free
        // on Windows WDDM, CUDA maps every registered range into each initialized GPU against the system-wide shared GPU memory limit (50-80% of RAM)
        size_t ram_free;
        size_t ram_total;
        ggml_backend_dev_memory(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), &ram_free, &ram_total);
        const size_t margin = 4ull*1024*1024*1024;
        size_t budget       = ram_total/2 > margin ? ram_total/2 - margin : 0;
#ifdef _WIN32
        size_t n_dev = 0;
        for (const auto & d : model.devices) {
            if (ggml_backend_dev_backend_reg(d.dev) == reg) {
                n_dev++;
            }
        }
        if (n_dev > 1) {
            budget /= n_dev;
        }
#endif
        // LLAMA_MOE_CACHE_PIN_GIB: budget in GiB, for models that own the machine
        if (const char * env = getenv("LLAMA_MOE_CACHE_PIN_GIB"); env != nullptr && *env != '\0') {
            budget = (size_t) (atof(env)*1024.0*1024.0*1024.0);
        }
        const size_t rem_free = ram_free > margin ? ram_free - margin : 0;
        const size_t rem      = std::min(budget > tab.total_bytes ? budget - tab.total_bytes : 0, rem_free);

        std::vector<std::pair<void *, size_t>> weights_new(ranges.begin(), ranges.end());
#if defined(__linux__)
        // HIP unmaps the pages of a range that it pins for the time of a copy, also those shared with a neighbour in flight:
        // weights that touch the same page are pinned as one range of whole pages
        {
            const uintptr_t page = sysconf(_SC_PAGESIZE);
            std::map<void *, size_t> merged;
            uintptr_t first = 0, last = 0;
            for (const auto & [ptr, size] : ranges) {
                const uintptr_t a = (uintptr_t) ptr & ~(page - 1), b = ((uintptr_t) ptr + size + page - 1) & ~(page - 1);
                if (last != 0 && a <= last) {
                    last = std::max(last, b);
                    continue;
                }
                if (last != 0) {
                    merged[(void *) first] = last - first;
                }
                first = a;
                last  = b;
            }
            merged[(void *) first] = last - first;
            ranges = std::move(merged);
            n_bytes = 0;
            for (const auto & r : ranges) {
                n_bytes += r.second;
            }
        }
#endif

        // each range is pinned exactly, because a copy that starts in a pinned range must end in it
        // a copy that starts outside, e.g. of the scales stored next to a weight, stays a pageable copy
        size_t n_pinned = 0;
        for (const auto & [ptr, size] : ranges) {
            if (size > rem - n_pinned || !pin_fn(ptr, size)) {
                break;
            }
            if (n_pinned == 0 && ranges.size() > 1) {
                LLAMA_LOG_INFO("%s: pinning %.2f MiB of mmap'd weights in place...\n", __func__, std::min(n_bytes, rem)/1024.0/1024.0);
            }
            const auto key = std::make_pair(reg, ptr);
            tab.entries.emplace(key, entry{ size, 1, unpin_fn });
            handles.push_back(key);
            for (const auto & w : weights_new) {
                if ((uintptr_t) w.first >= (uintptr_t) ptr && (uintptr_t) w.first + w.second <= (uintptr_t) ptr + size) {
                    ptrs.insert(w.first);
                }
            }
            n_pinned += size;
        }
        tab.total_bytes += n_pinned;

        // nothing is logged when nothing is pinned: registration is disabled or failed, or the first weight is over the budget
        if (n_pinned == n_bytes) {
            LLAMA_LOG_INFO("%s: pinned %.2f MiB of mmap'd weights in place, -lm mmap does not pin them\n", __func__, n_pinned/1024.0/1024.0);
        } else if (n_pinned > 0) {
            LLAMA_LOG_WARN("%s: pinned %.2f of %.2f MiB of mmap'd weights, uploads from the others are slower\n", __func__, n_pinned/1024.0/1024.0, n_bytes/1024.0/1024.0);
        }
        return n_pinned;
    }
};

}

struct llama_moe_cache::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        moe_cache_lru lru;

        // repacked experts: the bank has another layout than the model, a copy in pinned memory has it too
        ggml_backend_buffer_type_t buft_rp = nullptr;
        std::vector<size_t> stride;       // bytes of an expert in the bank
        int32_t n_extra = 0;              // slots after the cached ones, for the misses of a large batch
        int32_t n_lend = 0;               // slots after those, in the memory of the compute buffer of the prompts: only while it is idle

        // the state of the cache on the device, for the lookups within the graph (see build_lookup and ggml_internal_cache_assign)
        // a graph looks up all the layers of the group on one side: the host (lru and the slot maps) or the device
        // the state is copied to the other side before a graph that looks up there (see input)
        struct {
            ggml_context_ptr ctx;
            ggml_backend_buffer_ptr buf;
            ggml_tensor * map      = nullptr; // I32 [n_expert, n_layer]
            ggml_tensor * lru      = nullptr; // I32 the lists, the slots in use, the log
            ggml_tensor * crf      = nullptr; // F32 [n_expert, n_layer]
            ggml_tensor * last_use = nullptr; // I64 [n_expert, n_layer]
            ggml_tensor * clock    = nullptr; // I64 [n_layer + 2] then the hits and the misses
            ggml_tensor * decay    = nullptr; // F32 moe_cache_lru::device_tables
            bool    ok         = false; // the device looks up and fills the cache within the graph
            bool    host_newer = true;  // the host changed the cache since the last upload
            bool    dev_newer  = false; // the graphs since the last download may have changed the cache on the device
            int64_t counts[2]  = {};    // hits and misses of the device at the last download
        } dev;

        // one launch computes a token, see ggml_cuda_moe_iface: the slots of all layers of the group on the device, -1: not there or not yet
        struct {
            ggml_context_ptr ctx;
            ggml_backend_buffer_ptr buf;
            ggml_tensor * tab = nullptr;   // I32 [1, n_expert, layers of the group]
            std::vector<int32_t> mirror;   // the same as the device has it
            std::vector<uint8_t> loading;  // uploads to a slot that run
            struct batch { void * done; std::vector<int32_t> slots; };
            std::deque<batch> batches;     // uploads next to the kernels
            std::vector<void *> events;    // free ones
            std::vector<int32_t> queue;    // keys of the experts for the slots that a prompt left empty, the best one is the last
            struct old { int32_t slot; int64_t launch; };
            std::deque<old> retired;       // slots that launches from this one on do not read, they get the next missing experts
        } one;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_big = nullptr;   // the same for large batches of repacked experts
        ggml_tensor * slot_tab = nullptr;   // the same on the device, see group::one
        std::vector<const uint8_t *> host;  // the repacked experts
        std::vector<const uint8_t *> host2; // a copy of the second half in the memory of the other node, addressed like host
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
    };

    static constexpr int64_t max_batch = 32;

    // tokens per ubatch that look up and fill the cache within the graph (see build_lookup)
    static constexpr int64_t max_in_graph = 8;

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    std::unique_ptr<moe_cache_reader> reader;
    std::vector<moe_cache_reader::range> uploads;
    moe_cache_pins pins;

    // LLAMA_MOE_CACHE_REPACK=1
    size_t (*rp_size)(ggml_type, int64_t, int64_t) = nullptr;
    void   (*rp_expert)(ggml_type, const void *, void *, int64_t, int64_t) = nullptr;
    void   (*rp_set)(ggml_backend_t, void *, const void *, size_t) = nullptr;
    std::vector<ggml_backend_buffer_ptr> rp_bufs;
    std::unordered_map<const ggml_tensor *, int32_t> big_of; // slot_big -> layer
    std::vector<int32_t> count;
    static constexpr int64_t max_small = 24; // the kernels for a few tokens take slots up to here

    // Batches of this many tokens use nearly all the experts: the missing ones are uploaded before the ids are known.
    // Two halves of the extra slots take turns, one is filled while the layer before computes with the other
    int64_t min_blind = 0; // 0: off
    size_t n_blind = 0, n_waited = 0;
    void (*rp_side)(ggml_backend_t, void *, const void *, size_t) = nullptr;
    int  (*rp_event)(ggml_backend_t, int, void **) = nullptr;
    struct flow {
        void * used[2]   = {};  // the kernels are done with the half
        void * filled[2] = {};
        int    last      = -1;  // half of the layer before, 2: both, -1: none
    };
    std::vector<flow> flows; // by group
    struct seen_ids { ggml_backend_buffer_ptr buf; size_t size = 0; size_t n = 0; int32_t n_used = 0; void * done = nullptr; };
    std::vector<seen_ids> seen; // by layer, ids of a blind batch that are not counted yet

    // LLAMA_MOE_SPREAD=n: prompts of up to n tokens. A layer waits for its missing experts longer than it computes and three of four
    // links are idle: the cards share them, those next to the memory with the experts of the layer, and with LLAMA_MOE_SPREAD_COPY=1
    // also the others, which have a copy of the second half in their memory. The extra slots of a card are a ring.
    // Large batches get all missing experts some layers ahead. Small ones need a part of them: the most used ones come ahead, as many as
    // the link moves while the layer before computes, the others when the ids are known
    struct mate { int32_t ig; bool copy; };
    struct share {                               // of a layer
        int32_t   il = -1;
        int32_t   part[4] = {}, n[4] = {};       // by mate: part of the ring, experts in it
        int32_t * tab = nullptr;                 // [mates][n_expert] places
    };
    struct ring {
        std::vector<void *> used, filled;        // by part
        int64_t next = 0;
    };
    std::vector<ring> rings;                     // by group
    std::vector<std::vector<mate>> mates;        // by layer, its own card first
    std::vector<int32_t> next_of;                // by layer: the next one with experts in host memory, -1: none
    ggml_backend_buffer_ptr buf_places;
    std::vector<std::pair<void *, size_t>> copies;
    share   sh_ahead, sh_last;                   // planned for the next layer; its kernels have been launched
    int64_t spread_max = 0;
    float   spread_rate = 0.0f;                  // experts that a link moves while a layer computes 1000 tokens
    int32_t spread_ahead = 0;                    // experts of a layer that come ahead, INT32_MAX: all, the ids are not needed
    bool    spread_on = false;
    const bool spread_check = getenv("LLAMA_MOE_SPREAD_CHECK") != nullptr; // the card of the layer has the other parts too and compares
    int32_t ring_n = 0, ring_size = 0;
    int64_t n_shared = 0, n_sent = 0, n_late = 0, n_asked = 0;
    bool (*rp_spread)(ggml_backend_t, const void *, const ggml_cuda_moe_part *, int, const ggml_cuda_moe_host *) = nullptr;
    // the experts of a small batch that few tokens use: the CPU computes them sooner than they come to a card
    struct {
        float * x[2] = {}, * y[2] = {};
        int32_t * rows[2] = {};
        uint32_t * done = nullptr;
        size_t n_x = 0, n_y = 0; // tokens, rows
        uint32_t seq = 0;
        float ms_expert = 0.10f, ms_use = 0.025f, ms_link = 0.30f; // an expert on the CPU, a use more, an expert over a link
        int64_t n_experts = 0, n_uses = 0, n_layers = 0;
    } few;
    void * (*rp_alloc)(size_t) = nullptr;
    std::vector<const ggml_tensor *> cpu_x;      // inputs of the experts of the layer
    const ggml_tensor * cpu_w = nullptr;
    bool (*rp_area)(ggml_backend_t, void *, size_t) = nullptr;
    static constexpr int max_mates = 4;

    static int numa_of_device(ggml_backend_dev_t dev) {
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        int node = -1;
        if (props.device_id != nullptr) {
            if (FILE * f = fopen(format("/sys/bus/pci/devices/%s/numa_node", props.device_id).c_str(), "r")) {
                if (fscanf(f, "%d", &node) != 1) {
                    node = -1;
                }
                fclose(f);
            }
        }
        return node;
    }

    static int numa_of_memory(const void * p) {
        int node = -1;
#if defined(__linux__) && defined(SYS_move_pages)
        void * page = (void *) ((uintptr_t) p & ~(uintptr_t) 4095);
        if (syscall(SYS_move_pages, 0, 1ul, &page, nullptr, &node, 0) != 0) {
            node = -1;
        }
#endif
        return node;
    }

    void spread_init() {
        const char * env = getenv("LLAMA_MOE_SPREAD"), * rate = getenv("LLAMA_MOE_SPREAD_RATE"), * copy = getenv("LLAMA_MOE_SPREAD_COPY");
        spread_max  = env ? atoll(env) : 0;
        spread_rate = rate ? (float) atof(rate) : 70.0f;
        if (spread_max <= 0 || !host || groups.size() < 2) { // host: the experts have the types of the kernels
            spread_max = 0;
            return;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[groups[0].id].backend));
        rp_spread = (decltype(rp_spread)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_moe_spread");
        rp_area   = (decltype(rp_area))   ggml_backend_reg_get_proc_address(reg, "ggml_backend_moe_area");
        rp_alloc  = (decltype(rp_alloc))  ggml_backend_reg_get_proc_address(reg, "ggml_backend_moe_host_alloc");
        if (const char * c = getenv("LLAMA_MOE_SPREAD_CPU")) { // 0: off, or the three times in us
            float a = 0.0f, b = 0.0f, l = 0.0f;
            const int k = sscanf(c, "%f,%f,%f", &a, &b, &l);
            if (k == 3) {
                few.ms_expert = a/1000; few.ms_use = b/1000; few.ms_link = l/1000;
            } else if (a == 0.0f) {
                rp_alloc = nullptr;
            }
        }
        if (rp_spread == nullptr || rp_area == nullptr) {
            spread_max = 0;
            return;
        }
        std::vector<int> node;
        for (const group & g : groups) {
            node.push_back(numa_of_device(ggml_backend_get_device(devices[g.id].backend)));
        }
        rings.resize(groups.size());
        mates.resize(layers.size());
        next_of.assign(layers.size(), -1);
        std::vector<int32_t> all;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            for (int32_t il : groups[ig].layers) {
                all.push_back(il);
                const int at = numa_of_memory(layers[il].host[0]);
                mates[il].push_back({ (int32_t) ig, false });
                for (size_t k = 0; k < groups.size(); ++k) {
                    if (k != ig && at >= 0 && node[k] == at && mates[il].size() < max_mates) {
                        mates[il].push_back({ (int32_t) k, false });
                    }
                }
            }
        }
        std::sort(all.begin(), all.end());
        for (size_t i = 0; i + 1 < all.size(); ++i) {
            next_of[all[i]] = all[i + 1];
        }
        if (copy != nullptr && atoi(copy) > 0) {
            const int64_t t0 = ggml_time_us();
            for (int32_t il : all) {
                const int at = numa_of_memory(layers[il].host[0]);
                int other = -1;
                for (size_t k = 0; k < groups.size(); ++k) {
                    if (node[k] >= 0 && node[k] != at && at >= 0 && mates[il].size() < max_mates) {
                        other = node[k];
                        mates[il].push_back({ (int32_t) k, true });
                    }
                }
                if (other >= 0 && !copy_half(il, other)) {
                    LLAMA_LOG_WARN("%s: no memory for the copies of the experts, the cards of the other node do not take part\n", __func__);
                    for (auto & m : mates) {
                        m.erase(std::remove_if(m.begin(), m.end(), [](const mate & x) { return x.copy; }), m.end());
                    }
                    free_copies();
                    break;
                }
            }
            LLAMA_LOG_INFO("%s: copies of experts in the other memory node made in %.1f s\n", __func__, (ggml_time_us() - t0)/1e6);
        }
        size_t n = 0;
        for (int32_t il : all) {
            n += mates[il].size();
        }
        buf_places.reset(ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(ggml_backend_get_device(devices[groups[0].id].backend)),
            8*layers.size()*max_mates*groups[0].lru.n_expert*sizeof(int32_t)));
        LLAMA_LOG_INFO("%s: prompts of up to %d tokens: %.1f cards share the missing experts of a layer\n", __func__, (int) spread_max, (double) n/all.size());
    }

    // the second half of the experts of a layer in the memory of a node
    bool copy_half(int32_t il, int node) {
#if defined(__linux__) && defined(SYS_mbind)
        layer & l = layers[il];
        const group & g = groups[l.ig];
        const size_t half = g.lru.n_expert/2;
        size_t size = 0;
        for (size_t st : g.stride) {
            size += GGML_PAD(half*st, 4096);
        }
        size = GGML_PAD(size, (size_t) 2 << 20);
        void * p = mmap(nullptr, size + ((size_t) 2 << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) {
            return false;
        }
        uint8_t * b = (uint8_t *) GGML_PAD((uintptr_t) p, (size_t) 2 << 20);
        unsigned long mask = 1ul << node;
        madvise(b, size, MADV_HUGEPAGE);
        if (syscall(SYS_mbind, b, size, 2 /* MPOL_BIND */, &mask, 8*sizeof(mask), 0) != 0) {
            munmap(p, size + ((size_t) 2 << 20));
            return false;
        }
        size_t o = 0;
        struct part { uint8_t * dst; const uint8_t * src; size_t n; };
        std::vector<part> parts;
        for (size_t ip = 0; ip < g.stride.size(); ++ip) {
            const size_t st = g.stride[ip];
            l.host2.push_back(b + o - half*st);
            for (size_t k = 0; k < half*st; k += (size_t) 8 << 20) {
                parts.push_back({ b + o + k, l.host[ip] + half*st + k, std::min((size_t) 8 << 20, half*st - k) });
            }
            o += GGML_PAD(half*st, 4096);
        }
        std::atomic<size_t> next{0};
        std::vector<std::thread> threads;
        for (int i = 0; i < 12; ++i) {
            threads.emplace_back([&]() {
                for (size_t j; (j = next.fetch_add(1)) < parts.size(); ) {
                    memcpy(parts[j].dst, parts[j].src, parts[j].n);
                }
            });
        }
        for (auto & t : threads) {
            t.join();
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[g.id].backend));
        const auto pin = (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_register_host_buffer");
        if (pin == nullptr || !pin(b, size)) {
            munmap(p, size + ((size_t) 2 << 20));
            l.host2.clear();
            return false;
        }
        copies.push_back({ b, size });
        return true;
#else
        GGML_UNUSED(il); GGML_UNUSED(node);
        return false;
#endif
    }

    void free_copies() {
        if (copies.empty()) {
            return;
        }
#if defined(__linux__)
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[groups[0].id].backend));
        const auto unpin = (void (*)(void *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_unregister_host_buffer");
        for (auto & c : copies) {
            unpin(c.first);
            munmap(c.first, c.second);
        }
#endif
        copies.clear();
    }

    void set_spread(ggml_backend_sched_t sched, int64_t n_tokens) {
        spread_on = false;
        if (spread_max <= 0 || n_tokens <= max_small || n_tokens > spread_max) {
            return;
        }
        const int64_t n_part = llm_graph_moe_part();
        const size_t need = (size_t) std::min(n_tokens, n_part > 0 ? n_part : n_tokens)*n_expert_used*groups[0].ref[0]->ne[0]*sizeof(float) + 4096;
        for (const group & g : groups) {
            void * p = nullptr;
            size_t size = 0;
            ggml_backend_t b = devices[g.id].backend;
            if (!ggml_backend_sched_get_spare(sched, b, &p, &size) || size < need) {
                static bool told = false;
                if (!told) {
                    LLAMA_LOG_WARN("%s: %s has %.0f MiB for the experts of other cards, %.0f MiB are needed\n", __func__, ggml_backend_name(b), size/1048576.0, need/1048576.0);
                    told = true;
                }
                return;
            }
            rp_area(b, p, size);
        }
        int32_t n_extra = INT32_MAX;
        for (group & g : groups) {
            use_zone(g, false);
            n_extra = std::min(n_extra, g.n_extra);
        }
        int32_t n_max = 1, n_all = INT32_MAX, n_miss = 0;
        for (size_t il = 0; il < layers.size(); ++il) {
            if (!mates[il].empty()) {
                const moe_cache_lru & c = groups[mates[il][0].ig].lru;
                const int32_t n = c.n_expert - c.n_cached[il], k = mates[il].size();
                int32_t n_own = 0; // of the first half: the cards with a copy do not have them
                for (const mate & m : mates[il]) {
                    n_own += !m.copy;
                }
                n_max  = std::max(n_max, spread_check ? n + 1 : std::max((n + k - 1)/k, n_own < k ? (c.n_expert/2 + n_own - 1)/n_own : 0) + 8);
                n_all  = std::min(n_all, (int32_t) (n_tokens*spread_rate*k/1000.0f));
                n_miss = std::max(n_miss, n);
            }
        }
        spread_ahead = n_all >= n_miss ? INT32_MAX : n_all;
        ring_n = std::min(n_extra/n_max, 16);
        if (ring_n < (spread_check ? 2 : 3)) {
            return;
        }
        ring_size = n_extra/ring_n;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            ring & r = rings[ig];
            ggml_backend_t b = devices[groups[ig].id].backend;
            while ((int32_t) r.used.size() < ring_n) {
                r.used.push_back(nullptr);
                r.filled.push_back(nullptr);
                rp_event(b, 0, &r.used.back());
                rp_event(b, 0, &r.filled.back());
            }
            for (int32_t k = 0; k < ring_n; ++k) { // the parts may have had other bounds
                rp_event(b, 1, &r.used[k]);
            }
            r.next = 0;
            flows[ig].last = 2;
        }
        sh_ahead.il = sh_last.il = -1;
        spread_on = true;
    }

    // places for these experts of a layer on its cards, the least loaded one first, and the uploads; false: no room
    bool share_add(share & x, const std::vector<int32_t> & v) {
        const std::vector<mate> & m = mates[x.il];
        const layer & l = layers[x.il];
        const int32_t n_expert = groups[l.ig].lru.n_expert;
        std::vector<int32_t> of(v.size());
        int32_t n[max_mates];
        std::copy(x.n, x.n + max_mates, n);
        for (size_t i = 0; i < v.size(); ++i) {
            int32_t best = -1;
            for (size_t q = 0; q < m.size(); ++q) {
                if ((!m[q].copy || v[i] >= n_expert/2) && n[q] < ring_size && (best < 0 || n[q] < n[best] || (n[q] == n[best] && m[q].copy))) {
                    best = q;
                }
            }
            if (best < 0) {
                return false;
            }
            of[i] = best;
            n[best]++;
        }
        for (size_t q = 0; q < m.size(); ++q) {
            const group & g = groups[m[q].ig];
            fills.clear();
            for (size_t i = 0; i < v.size(); ++i) {
                if (of[i] == (int32_t) q || (q == 0 && spread_check)) {
                    const int32_t place = g.n_slots + x.part[q]*ring_size + x.n[q]++;
                    x.tab[q*n_expert + v[i]] = place;
                    fills.push_back({ v[i], place });
                }
            }
            if (!fills.empty()) {
                rp_upload(devices[g.id].backend, g, l, true, m[q].copy);
                n_sent += fills.size();
            }
        }
        return true;
    }

    // the experts of a layer that come before its ids are known
    share share_plan(int32_t il) {
        const std::vector<mate> & m = mates[il];
        moe_cache_lru & c = groups[layers[il].ig].lru;
        const int32_t * slots = c.slot_map[il];
        share x;
        x.il  = il;
        x.tab = (int32_t *) ggml_backend_buffer_get_base(buf_places.get()) + (size_t) (il*8 + (maps_next[il]++ & 7))*max_mates*c.n_expert;
        for (size_t q = 0; q < m.size(); ++q) {
            ring & r = rings[m[q].ig];
            x.part[q] = r.next++ % ring_n;
            rp_event(devices[groups[m[q].ig].id].backend, 2, &r.used[x.part[q]]);
            int32_t * t = x.tab + q*c.n_expert;
            for (int32_t e = 0; e < c.n_expert; ++e) {
                t[e] = q == 0 && slots[e] < c.n_slots ? slots[e] : -1;
            }
        }
        std::vector<int32_t> v;
        for (int32_t e = 0; e < c.n_expert; ++e) {
            if (slots[e] >= c.n_slots) {
                v.push_back(e);
            }
        }
        if ((int32_t) v.size() > spread_ahead) {
            const float * r = c.slow.data() + c.make_key(il, 0);
            std::partial_sort(v.begin(), v.begin() + spread_ahead, v.end(), [&](int32_t a, int32_t b) { return r[a] != r[b] ? r[a] > r[b] : a < b; });
            v.resize(spread_ahead);
            std::sort(v.begin(), v.end());
        }
        if (!share_add(x, v)) {
            x.il = -1;
        }
        return x;
    }

    // the inputs of the experts and their weights come with the ids
    void cpu_find(ggml_cgraph * graph, const ggml_tensor * dst, int64_t n_ids) {
        cpu_x.clear();
        cpu_w = nullptr;
        if (rp_alloc == nullptr || spread_check) {
            return;
        }
        int64_t n = 0;
        const ggml_tensor * w = nullptr;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            const ggml_tensor * t = ggml_graph_node(graph, i);
            if (t->op == GGML_OP_MUL_MAT_ID && t->src[3] == dst && t->src[1]->ne[0] == 2560) {
                const ggml_tensor * x = t->src[1];
                if (cpu_x.empty() || cpu_x.back()->data != x->data) {
                    cpu_x.push_back(x);
                    n += x->ne[2];
                    if (!ggml_is_contiguous(x) || x->type != GGML_TYPE_F32) {
                        return;
                    }
                }
            }
            if (w == nullptr && t->op == GGML_OP_MUL && t->src[0]->op == GGML_OP_MUL_MAT_ID && t->src[0]->src[3] == dst) {
                w = t->src[1]->view_src ? t->src[1]->view_src : t->src[1];
            }
        }
        if (w == nullptr || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || ggml_nelements(w) != n_ids || n*n_expert_used != n_ids) {
            return;
        }
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            const ggml_tensor * t = ggml_graph_node(graph, i);
            if (t == w || t == w->view_src || t == cpu_x[0]->view_src) {
                return; // not computed yet
            }
        }
        cpu_w = w;
        if (few.done == nullptr) {
            few.done = (uint32_t *) rp_alloc(4096);
            *few.done = 0;
        }
        if (few.n_x < (size_t) n) { // at most twice: freeing pinned memory waits for the cards
            few.n_x = std::max(n, spread_max);
            for (int k = 0; k < 2; ++k) {
                few.x[k]    = (float *)   rp_alloc(few.n_x*2560*sizeof(float));
                few.rows[k] = (int32_t *) rp_alloc((few.n_x*(1 + n_expert_used) + 1)*sizeof(int32_t));
            }
        }
        if (few.n_y == 0) {
            few.n_y = 4096;
            for (int k = 0; k < 2; ++k) {
                few.y[k] = (float *) rp_alloc(few.n_y*2560*sizeof(float));
            }
        }
    }

    // takes the experts from v that the CPU computes in the time in which the links bring the others
    void cpu_take(int32_t il, std::vector<int32_t> & v, ggml_cuda_moe_host & res) {
        const layer & l = layers[il];
        const int k = few.seq & 1;
        std::sort(v.begin(), v.end(), [&](int32_t a, int32_t b) { return count[a] != count[b] ? count[a] < count[b] : a < b; });
        const float link = few.ms_link/mates[il].size();
        float ms = 0.0f;
        size_t n = 0, n_uses = 0;
        for (; n < v.size() && n_uses + count[v[n]] <= few.n_y; ++n) {
            const float more = few.ms_expert + few.ms_use*count[v[n]];
            if (ms + more > link*(v.size() - n)) {
                break;
            }
            ms     += more;
            n_uses += count[v[n]];
        }
        if (n == 0) {
            return;
        }
        auto b = std::make_shared<llama_moe_host_batch>();
        const int32_t n_expert = groups[l.ig].lru.n_expert;
        std::vector<int32_t> at(n_expert, -1);
        for (size_t i = n; i-- > 0; ) { // the largest ones first
            const int32_t e = v[i];
            at[e] = b->uses.size();
            b->experts.push_back(e);
            b->first.push_back(at[e]);
            b->uses.resize(b->uses.size() + count[e]);
        }
        b->first.push_back(b->uses.size());
        const int32_t * ids = (const int32_t *) ggml_backend_buffer_get_base(seen[il].buf.get());
        const float   * wt  = (const float *) (few.rows[k] + few.n_x + 1);
        const int32_t n_tokens = ggml_nelements(cpu_w)/n_expert_used;
        int32_t row = 0;
        for (int32_t t = 0; t < n_tokens; ++t) {
            few.rows[k][t] = row;
            for (int32_t i = 0; i < n_expert_used; ++i) {
                const size_t j = (size_t) t*n_expert_used + i;
                if (at[ids[j]] >= 0) {
                    b->uses[at[ids[j]]++] = { t, row++, wt[j] };
                }
            }
        }
        few.rows[k][n_tokens] = row;
        for (int ip = 0; ip < 3; ++ip) {
            b->w[ip]      = l.host[ip];
            b->stride[ip] = groups[l.ig].stride[ip];
        }
        b->x        = few.x[k];
        b->n_tokens = n_tokens;
        b->y        = few.y[k];
        b->done     = few.done;
        b->seq      = ++few.seq;
        res.y    = b->y;
        res.rows = few.rows[k];
        res.done = few.done;
        res.seq  = b->seq;
        host->batch(std::move(b));
        v.erase(v.begin(), v.begin() + n);
        few.n_layers++;
        few.n_experts += n;
        few.n_uses    += n_uses;
    }

    // the experts of the layer that its card does not have, in parts for the cards; false: too many for that
    bool copy_spread(ggml_backend_t backend, int32_t il, const ggml_tensor * sel, ggml_tensor * dst, ggml_cgraph * graph) {
        moe_cache_lru & c = groups[layers[il].ig].lru;
        const std::vector<mate> & m = mates[il];
        if (sh_last.il >= 0) { // its kernels are in the queues now
            const std::vector<mate> & o = mates[sh_last.il];
            for (size_t q = 0; q < o.size(); ++q) {
                rp_event(devices[groups[o[q].ig].id].backend, 1, &rings[o[q].ig].used[sh_last.part[q]]);
            }
            sh_last.il = -1;
        }
        share x = sh_ahead.il == il ? sh_ahead : share_plan(il);
        sh_ahead.il = -1;
        if (x.il < 0) {
            return false;
        }
        ggml_cuda_moe_host add = {};
        if (spread_ahead == INT32_MAX) {
            count_seen(backend, il, false, true, true);
            read_seen(backend, il, sel);
        } else {
            count_seen(backend, il, true, true, true);
            read_seen(backend, il, sel);
            cpu_find(graph, dst, ggml_nelements(sel));
            if (cpu_w != nullptr) {
                const int k = few.seq & 1;
                float * p = few.x[k];
                for (const ggml_tensor * x : cpu_x) {
                    ggml_backend_tensor_get_async(backend, x, p, 0, ggml_nbytes(x));
                    p += ggml_nelements(x);
                }
                ggml_backend_tensor_get_async(backend, cpu_w, few.rows[k] + few.n_x + 1, 0, ggml_nbytes(cpu_w));
                add.x = few.x[k];
            }
            ggml_backend_synchronize(backend);
            count_seen(backend, il, true, true, true); // count[] has the uses
            std::vector<int32_t> v;
            for (int32_t e = 0; e < c.n_expert; ++e) {
                bool here = count[e] == 0;
                n_asked += !here;
                for (size_t q = 0; q < m.size() && !here; ++q) {
                    here = x.tab[q*c.n_expert + e] >= 0;
                }
                if (!here) {
                    v.push_back(e);
                }
            }
            if (cpu_w != nullptr && !v.empty()) {
                cpu_take(il, v, add);
            }
            if (!share_add(x, v)) {
                GGML_ASSERT(add.y == nullptr);
                return false;
            }
            n_late += v.size();
        }
        ggml_cuda_moe_part parts[max_mates];
        int n_parts = 0;
        int32_t n = 0;
        for (size_t q = 0; q < m.size(); ++q) {
            const group & g = groups[m[q].ig];
            ggml_backend_t b = devices[g.id].backend;
            ring & r = rings[m[q].ig];
            rp_event(b, 3, &r.filled[x.part[q]]);
            rp_event(b, 4, &r.filled[x.part[q]]);
            n += x.n[q];
            if (q > 0 && x.n[q] > 0) {
                parts[n_parts++] = { b, { g.banks[0]->data, g.banks[1]->data, g.banks[2]->data }, x.tab + q*c.n_expert };
            }
        }
        n_shared++;
        size_t st = 0;
        for (size_t y : groups[layers[il].ig].stride) {
            st += y;
        }
        stats_large.hits   += c.n_expert - n;
        stats_large.misses += n;
        stats_large.bytes  += n*st;
        ggml_backend_tensor_set_async(backend, dst, x.tab, 0, ggml_nbytes(layers[il].slot_big));
        rp_spread(backend, dst->data, parts, n_parts, &add);
        sh_last = x;
        if (next_of[il] >= 0) {
            sh_ahead = share_plan(next_of[il]);
        }
        return true;
    }

    bool blind_init() {
        const char * env = getenv("LLAMA_MOE_CACHE_BLIND");
        min_blind = env ? atoll(env) : 0;
        if (min_blind <= 0 || rp_set == nullptr) {
            return false;
        }
        flows.resize(groups.size());
        seen.resize(layers.size());
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            if (groups[ig].buft_rp == nullptr) {
                continue;
            }
            ggml_backend_t b = devices[groups[ig].id].backend;
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(b));
            rp_side  = (decltype(rp_side))  ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_raw_side");
            rp_event = (decltype(rp_event)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_side_event");
            group & g = groups[ig];
            g.lru.min_cached = g.lru.n_expert - g.n_extra/2;
            if (g.lru.min_cached > 0 && (int64_t) g.lru.min_cached*g.layers.size() > g.n_slots) {
                LLAMA_LOG_WARN("%s: %d slots are not enough for %zu layers with %d each, large batches wait for the ids\n", __func__, g.n_slots, g.layers.size(), g.lru.min_cached);
                g.lru.min_cached = 0;
            }
            for (int h = 0; h < 2; ++h) {
                rp_event(b, 0, &flows[ig].used[h]);
                rp_event(b, 0, &flows[ig].filled[h]);
            }
        }
        return true;
    }

    // the frequency of the experts in a batch that has been computed, the best of the missing ones get slots.
    // Their uploads are in the order of the kernels, which may still read the slots of other layers. If late, they are left in fills
    // only: the use is counted, the cache stays
    void count_seen(ggml_backend_t backend, int32_t il, bool wait, bool late = false, bool only = false) {
        fills.clear();
        if (seen.empty() || seen[il].n == 0) {
            return;
        }
        seen_ids & q = seen[il];
        if (!wait && !rp_event(backend, 6, &q.done)) {
            return;
        }
        layer & l = layers[il];
        group & g = groups[l.ig];
        moe_cache_lru & c = g.lru;
        const int32_t * p = (const int32_t *) ggml_backend_buffer_get_base(q.buf.get());
        count.assign(c.n_expert, 0);
        for (size_t i = 0; i < q.n; ++i) {
            count[p[i]]++;
        }
        const size_t n_tokens = q.n/q.n_used;
        q.n = 0;
        std::vector<int32_t> & miss = c.misses;
        miss.clear();
        if (++c.seen_gen == 0) {
            std::fill(c.seen.begin(), c.seen.end(), 0);
            c.seen_gen = 1;
        }
        int32_t * slots = c.slot_map[il];
        const float keep = std::exp(-(float) n_tokens/c.slow_tokens);
        for (int32_t e = 0; e < c.n_expert; ++e) {
            float & r = c.slow[c.make_key(il, e)];
            r = r*keep + (1.0f - keep)*count[e]/n_tokens;
            if (count[e] == 0) {
                continue;
            }
            c.seen[e] = c.seen_gen;
            const int32_t key = c.make_key(il, e);
            c.use_batch(il, key, count[e], n_tokens);
            if (slots[e] < c.n_slots) {
                c.move(slots[e], c.class_of(key));
            } else {
                miss.push_back(e);
            }
        }
        if (only) {
            return;
        }
        std::sort(miss.begin(), miss.end(), [&](int32_t a, int32_t b) { return count[a] != count[b] ? count[a] > count[b] : a < b; });
        fills.clear();
        for (int32_t e : miss) {
            const int32_t key = c.make_key(il, e), s = c.victim(il), was = c.key_of[s];
            if (was >= 0 && (c.crf[key] <= 2.0f*c.crf[was] || fills.size() >= 32)) {
                break;
            }
            take_slot(g, il, e, s);
        }
        if (!late) {
            rp_upload(backend, g, l);
        }
    }

    void take_slot(group & g, int32_t il, int32_t e, int32_t s) {
        moe_cache_lru & c = g.lru;
        const int32_t key = c.make_key(il, e), was = c.key_of[s];
        if (was >= 0) {
            c.slot_map[c.key_layer(was)][c.key_expert(was)] = c.empty;
            c.n_cached[c.key_layer(was)]--;
        } else {
            c.n_filled++;
        }
        c.key_of[s] = key;
        c.n_cached[il]++;
        c.slot_map[il][e] = s;
        c.move(s, c.class_of(key));
        fills.push_back({ e, s });
    }

    void use_zone(group & g, bool cache) {
        if (g.buft_rp == nullptr || min_blind == 0) {
            return;
        }
        const int32_t n = g.n_slots + (cache ? g.n_extra : 0);
        if (cache) {
            flows[&g - groups.data()].last = 2; // the next upload waits for the kernels that read the zone
        }
        if (g.lru.n_slots != n) {
            g.lru.resize(n);
        }
    }

    // ---- tokens that one launch computes. The device has a table of the slots and leaves the missing experts to the host.
    // Between two launches they get slots, their uploads run while the next token is computed without them
    std::unique_ptr<llama_moe_host> host;
    std::vector<llama_moe_host_use> uses;                // not planned yet
    std::unordered_map<const void *, int32_t> tab_of;    // table -> layer
    void (*set_iface)(const ggml_cuda_moe_iface *) = nullptr;

    void one_init() {
        const char * vm = getenv("GGML_CUDA_VM"), * nt = getenv("LLAMA_MOE_HOST_THREADS");
        const int n_threads = nt ? atoi(nt) : 9; // of a NUMA node
        if (vm == nullptr || atoi(vm) <= 0 || min_blind <= 0 || n_threads <= 0 || cpu_share_q > 0 || trace != nullptr || n_expert_used != 10 || !llama_moe_host::supported()) {
            return;
        }
        for (const group & g : groups) {
            const auto & r = g.ref;
            if (g.n_slots == 0 || g.buft_rp == nullptr || r.size() != 3 || r[0]->type != GGML_TYPE_Q4_K || r[1]->type != GGML_TYPE_Q4_K || r[2]->type != GGML_TYPE_Q5_1 ||
                    r[0]->ne[0] != 2560 || r[0]->ne[1] != 640 || r[1]->ne[0] != 2560 || r[1]->ne[1] != 640 || r[2]->ne[0] != 640 || r[2]->ne[1] != 2560 || r[0]->ne[2] != 512) {
                return;
            }
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[groups[0].id].backend));
        set_iface = (decltype(set_iface)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_moe_iface");
        if (set_iface == nullptr) {
            return;
        }
        for (group & g : groups) {
            const int64_t n = g.ref[0]->ne[2], nl = g.layers.size();
            ggml_init_params params = { (size_t) (nl + 1)*ggml_tensor_overhead(), nullptr, true };
            g.one.ctx.reset(ggml_init(params));
            g.one.tab = ggml_new_tensor_3d(g.one.ctx.get(), GGML_TYPE_I32, 1, n, nl);
            ggml_format_name(g.one.tab, "moe_cache.slot_tab");
            for (int64_t k = 0; k < nl; ++k) {
                ggml_tensor * t = ggml_view_2d(g.one.ctx.get(), g.one.tab, 1, n, sizeof(int32_t), k*n*sizeof(int32_t));
                ggml_format_name(t, "moe_cache.slot_tab-%d", g.layers[k]);
                layers[g.layers[k]].slot_tab = t;
            }
            g.one.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(g.one.ctx.get(), ggml_backend_get_default_buffer_type(devices[g.id].backend)));
            if (!g.one.buf) {
                throw std::runtime_error("no memory for the slot tables of the MoE cache");
            }
            ggml_backend_buffer_set_usage(g.one.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            g.one.mirror.assign(n*nl, -1);
            g.one.loading.assign(g.n_slots + g.n_extra + g.n_lend, 0);
            ggml_backend_tensor_set(g.one.tab, g.one.mirror.data(), 0, ggml_nbytes(g.one.tab));
            for (int32_t il : g.layers) {
                tab_of[layers[il].slot_tab->data] = il;
            }
        }
        host = std::make_unique<llama_moe_host>(n_threads);
        const ggml_cuda_moe_iface iface = {
            this,
            [](void * ctx, ggml_tensor * node) { ((impl *) ctx)->one_lookup(node); },
            [](void * ctx, const void * table, const void ** base, int32_t * pairs, int max, int64_t launch, int running) { return ((impl *) ctx)->one_changes(table, base, pairs, max, launch, running); },
            [](void * ctx, const ggml_cuda_moe_layer * l, int n) { ((impl *) ctx)->one_launch(l, n); },
        };
        set_iface(&iface);
        LLAMA_LOG_INFO("%s: one launch per token, up to %d threads of a node compute the missing experts\n", __func__, n_threads);
    }

    // the compute buffer of the prompts is idle: its memory holds experts
    bool single_on = false;
    void set_single(bool on) {
        if (single_on == on) {
            return;
        }
        single_on = on;
        for (group & g : groups) {
            if (on || g.n_lend == 0 || g.lru.n_slots <= g.n_slots + g.n_extra) {
                continue;
            }
            ggml_backend_t backend = devices[g.id].backend;
            ggml_backend_synchronize(backend); // the kernels that read them
            for (auto & b : g.one.batches) {
                while (!rp_event(backend, 6, &b.done)) {
                    std::this_thread::yield();
                }
                g.one.events.push_back(b.done);
            }
            g.one.batches.clear();
            g.one.queue.clear();
            g.one.retired.clear();
            std::fill(g.one.loading.begin(), g.one.loading.end(), 0);
            g.lru.resize(g.n_slots + g.n_extra);
        }
    }

    // all the slots for the tokens that one launch computes. After a prompt many are empty: they get the experts it used most
    void one_zone(ggml_backend_t backend, group & g) {
        const int32_t n = g.n_slots + g.n_extra + (single_on ? g.n_lend : 0);
        if (g.lru.n_slots == n) {
            return;
        }
        ggml_backend_synchronize(backend);
        flows[&g - groups.data()].last = 2;
        moe_cache_lru & c = g.lru;
        c.resize(n);
        for (int32_t il : g.layers) {
            count_seen(backend, il, true, true, true);
        }
        std::vector<std::pair<float, int32_t>> v;
        for (int32_t il : g.layers) {
            for (int32_t e = 0; e < c.n_expert; ++e) {
                const int32_t key = c.make_key(il, e);
                const float   r   = c.slot_map[il][e] < c.n_slots ? 0.0f : c.rate(key);
                if (r > 0.0f) {
                    v.push_back({ r, key });
                }
            }
        }
        const size_t k = std::min<size_t>(v.size(), c.n_slots - c.n_filled);
        std::partial_sort(v.begin(), v.begin() + k, v.end(), std::greater<>());
        g.one.queue.clear();
        for (size_t i = k; i-- > 0;) {
            g.one.queue.push_back(v[i].second);
        }
    }

    // an upload of these experts of the group next to the kernels
    void one_upload(ggml_backend_t backend, group & g, std::vector<std::pair<int32_t, moe_cache_lru::fill>> & v) {
        std::vector<int32_t> slots;
        std::stable_sort(v.begin(), v.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
        for (size_t i = 0; i < v.size();) {
            fills.clear();
            const int32_t il = v[i].first;
            for (; i < v.size() && v[i].first == il; ++i) {
                fills.push_back(v[i].second);
                g.one.loading[v[i].second.slot]++;
                slots.push_back(v[i].second.slot);
            }
            rp_upload(backend, g, layers[il], true);
        }
        void * ev = nullptr;
        if (g.one.events.empty()) {
            rp_event(backend, 0, &ev);
        } else {
            ev = g.one.events.back();
            g.one.events.pop_back();
        }
        rp_event(backend, 3, &ev);
        g.one.batches.push_back({ ev, std::move(slots) });
    }

    static constexpr size_t n_retired = 48;
    static void one_revive(group & g) {
        for (const auto & o : g.one.retired) {
            g.one.loading[o.slot]--;
        }
        g.one.retired.clear();
    }

    // Slots for the missing experts of the last tokens: those with the least use leave.
    // While launches still read the slots they come from those retired before, in time for the next launch in most cases
    void one_plan(ggml_backend_t backend, int32_t ig, int64_t launch, int running) {
        group & g = groups[ig];
        moe_cache_lru & c = g.lru;
        auto & old = g.one.retired;
        if (running == 0) {
            one_revive(g);
        }
        std::vector<int32_t> miss;
        size_t k = 0;
        for (const llama_moe_host_use & u : uses) {
            if (layers[u.il].ig != ig) {
                uses[k++] = u;
                continue;
            }
            size_t n_card = 0;
            for (int32_t i = 0; i < n_expert_used; ++i) {
                const int32_t e = u.ids[i] & 0xFFFF, key = c.make_key(u.il, e), s = c.slot_map[u.il][e];
                n_card += u.ids[i] >> 16 & 1;
                c.use(u.il, key);
                if (s < c.n_slots) {
                    c.move(s, c.class_of(key));
                    const auto o = std::find_if(old.begin(), old.end(), [&](const auto & x) { return x.slot == s; });
                    if (o != old.end()) {
                        g.one.loading[s]--;
                        old.erase(o);
                    }
                } else if (std::find(miss.begin(), miss.end(), key) == miss.end()) {
                    miss.push_back(key);
                }
            }
            c.clock[u.il]++;
            stats_small.hits   += n_card;
            stats_small.misses += n_expert_used - n_card;
            stats_small.cpu    += n_expert_used - n_card;
        }
        uses.resize(k);
        const bool alone = g.one.batches.empty();
        std::vector<std::pair<int32_t, moe_cache_lru::fill>> v;
        auto take = [&](int32_t key, int32_t s) {
            c.crf[key] = std::max(1.0f, c.crf[key]);
            fills.clear();
            take_slot(g, c.key_layer(key), c.key_expert(key), s);
            v.push_back({ c.key_layer(key), fills.back() });
        };
        size_t i = 0;
        for (; i < miss.size() && c.n_filled < c.n_slots; ++i) {
            take(miss[i], c.victim(c.key_layer(miss[i])));
        }
        for (; running > 0 && i < miss.size() && !old.empty() && old.front().launch + running <= launch; ++i) {
            g.one.loading[old.front().slot]--;
            take(miss[i], old.front().slot);
            old.pop_front();
        }
        if (c.n_filled == c.n_slots && (running > 0 || i < miss.size())) {
            std::vector<std::pair<float, int32_t>> w;
            w.reserve(c.n_slots);
            for (int32_t s = 0; s < c.n_slots; ++s) {
                const int32_t key = c.key_of[s];
                if (c.clock[c.key_layer(key)] - c.last_use[key] > 1 && (running == 0 || g.one.loading[s] == 0)) {
                    w.push_back({ c.rate(key), s });
                }
            }
            const size_t n = std::min(running > 0 ? n_retired - std::min(n_retired, old.size()) : miss.size() - i, w.size());
            std::partial_sort(w.begin(), w.begin() + n, w.end());
            for (size_t j = 0; j < n; ++j) {
                if (running > 0) {
                    old.push_back({ w[j].second, launch });
                    g.one.loading[w[j].second]++;
                } else {
                    take(miss[i + j], w[j].second);
                }
            }
        }
        if (!v.empty()) {
            one_upload(backend, g, v);
            if (alone && (ig != 0 || running > 0)) { // the card waits for those before it in any case: the upload is done by then
                rp_event(backend, 7, &g.one.batches.back().done);
                for (int32_t s : g.one.batches.back().slots) {
                    g.one.loading[s]--;
                }
                g.one.batches.back().slots.clear();
            }
        }
        // the rest of the slots, as much as the link moves in about the time of a token
        v.clear();
        while (!g.one.queue.empty() && v.size() < (running > 0 ? 12u : 40u)) {
            const int32_t key = g.one.queue.back();
            if (c.n_filled == c.n_slots) {
                g.one.queue.clear();
                break;
            }
            g.one.queue.pop_back();
            if (c.slot_map[c.key_layer(key)][c.key_expert(key)] >= c.n_slots) {
                take(key, c.victim(c.key_layer(key)));
            }
        }
        if (!v.empty()) {
            one_upload(backend, g, v);
        }
    }

    // the kernels of other graphs wait for the uploads
    void one_settle() {
        for (group & g : groups) {
            one_revive(g);
            if (g.one.batches.empty()) {
                continue;
            }
            rp_event(devices[g.id].backend, 4, &g.one.batches.back().done);
            for (auto & b : g.one.batches) {
                g.one.events.push_back(b.done);
            }
            g.one.batches.clear();
            std::fill(g.one.loading.begin(), g.one.loading.end(), 0);
        }
    }

    void one_lookup(const ggml_tensor * node) {
        const int32_t il = tab_of.at(node->src[0]->data);
        layer & l = layers[il];
        group & g = groups[l.ig];
        ggml_backend_t backend = devices[g.id].backend;
        one_settle();
        const ggml_tensor * sel = node->src[1];
        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);
        one_zone(backend, g);
        size_t n_hit = 0;
        if (!g.lru.plan(il, ids.data(), ids.size(), ids.size()/n_expert_used, n_expert_used, 0, [](size_t) { return (size_t) 0; }, fills, cpu, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        rp_upload(backend, g, l);
        stats_small.hits   += n_hit;
        stats_small.misses += fills.size();
        const int64_t n = l.slot_tab->ne[1];
        int32_t * m = g.one.mirror.data() + (l.slot_tab->view_offs/sizeof(int32_t));
        for (int64_t e = 0; e < n; ++e) {
            const int32_t s = g.lru.slot_map[il][e];
            m[e] = s < g.lru.n_slots ? s : -1;
        }
        ggml_backend_tensor_set_async(backend, l.slot_tab, m, 0, n*sizeof(int32_t));
    }

    int one_changes(const void * table, const void ** base, int32_t * pairs, int max, int64_t launch, int running) {
        const int32_t ig = layers[tab_of.at(table)].ig;
        group & g = groups[ig];
        ggml_backend_t backend = devices[g.id].backend;
        while (!g.one.batches.empty() && rp_event(backend, 6, &g.one.batches.front().done)) {
            for (int32_t s : g.one.batches.front().slots) {
                g.one.loading[s]--;
            }
            g.one.events.push_back(g.one.batches.front().done);
            g.one.batches.pop_front();
        }
        host->used(uses);
        if (running == 0) {
            one_zone(backend, g);
        }
        one_plan(backend, ig, launch, running);
        *base = g.one.tab->data;
        const int32_t n_expert = g.lru.n_expert;
        int n = 0;
        for (size_t k = 0; k < g.layers.size(); ++k) {
            const int32_t * m = g.lru.slot_map[g.layers[k]];
            int32_t * t = g.one.mirror.data() + k*n_expert;
            for (int32_t e = 0; e < n_expert; ++e) {
                const int32_t s = m[e] < g.lru.n_slots && g.one.loading[m[e]] == 0 ? m[e] : -1;
                if (s != t[e]) {
                    GGML_ASSERT(n < max);
                    t[e] = s;
                    pairs[2*n]     = (int32_t) (k*n_expert) + e;
                    pairs[2*n + 1] = s;
                    n++;
                }
            }
        }
        return n;
    }

    void one_launch(const ggml_cuda_moe_layer * p, int n) {
        std::vector<llama_moe_host_layer> v;
        for (int i = 0; i < n; ++i) {
            const int32_t il = tab_of.at(p[i].table);
            const layer & l = layers[il];
            const group & g = groups[l.ig];
            v.push_back({ { l.host[0], l.host[1], l.host[2] }, { g.stride[0], g.stride[1], g.stride[2] }, p[i].req, p[i].res, p[i].tok, p[i].seq, il, p[i].stop });
        }
        host->launch(std::move(v));
    }

    // false: too many experts are missing for one half
    bool copy_blind(ggml_backend_t backend, int32_t il, const ggml_tensor * sel, ggml_tensor * dst) {
        layer & l = layers[il];
        group & g = groups[l.ig];
        flow  & w = flows[l.ig];
        moe_cache_lru & c = g.lru;
        const int32_t half = g.n_extra/2;
        if (w.last >= 0) {
            for (int h = 0; h < 2; ++h) {
                if (w.last == h || w.last == 2) {
                    rp_event(backend, 1, &w.used[h]);
                }
            }
        }
        // behind the upload on the side stream: it would have to wait for the same kernels in the queue of the device
        count_seen(backend, il, false, true);
        const std::vector<moe_cache_lru::fill> late = fills;
        int32_t * slots = c.slot_map[il];
        fill_even(backend, il);
        int32_t n = 0;
        for (int32_t e = 0; e < c.n_expert; ++e) {
            n += slots[e] >= c.n_slots;
        }
        if (n > half && c.min_cached > 0) { // slots of layers that have more than they need
            fills.clear();
            if (++c.seen_gen == 0) {
                std::fill(c.seen.begin(), c.seen.end(), 0);
                c.seen_gen = 1;
            }
            for (int32_t e = 0; e < c.n_expert; ++e) {
                c.seen[e] = slots[e] < c.n_slots ? c.seen_gen : c.seen[e]; // those of this layer stay
            }
            for (int32_t e = 0; e < c.n_expert && n > half; ++e) {
                if (slots[e] >= c.n_slots) {
                    const int32_t key = c.make_key(il, e);
                    c.crf[key]      = std::max(1.0f, c.crf[key]);
                    c.last_use[key] = c.clock[il];
                    c.seen[e]       = c.seen_gen;
                    take_slot(g, il, e, c.victim(il));
                    n--;
                }
            }
            rp_upload(backend, g, l);
        }
        if (n > half) {
            fills = late;
            rp_upload(backend, g, l);
            n_waited++;
            return false;
        }
        const int h = w.last == 0 ? 1 : 0;
        // the places are read by an upload that is still in flight: a copy for each batch in flight
        std::vector<int32_t> & big = maps[(il*8 + (maps_next[il]++ & 7))];
        big.resize(c.n_expert);
        fills.clear();
        for (int32_t e = 0, i = 0; e < c.n_expert; ++e) {
            big[e] = slots[e] < c.n_slots ? slots[e] : c.n_slots + h*half + i++;
            if (slots[e] >= c.n_slots) {
                fills.push_back({ e, big[e] });
            }
        }
        n_blind++;
        rp_event(backend, 2, &w.used[h]);
        rp_upload(backend, g, l, true);
        rp_event(backend, 3, &w.filled[h]);
        rp_event(backend, 4, &w.filled[h]);
        w.last = h;
        fills  = late;
        rp_upload(backend, g, l);
        size_t st = 0;
        for (size_t x : g.stride) {
            st += x;
        }
        stats_large.hits   += c.n_expert - n;
        stats_large.misses += n;
        stats_large.bytes  += n*st;
        ggml_backend_tensor_set_async(backend, dst, big.data(), 0, ggml_nbytes(l.slot_big));

        read_seen(backend, il, sel);
        return true;
    }

    // nothing is known yet: the same share of the slots for every layer
    void fill_even(ggml_backend_t backend, int32_t il) {
        layer & l = layers[il];
        group & g = groups[l.ig];
        moe_cache_lru & c = g.lru;
        if (c.n_filled < c.n_slots) {
            const int32_t * slots = c.slot_map[il];
            fills.clear();
            const int32_t share = c.n_slots/g.layers.size();
            for (int32_t e = 0; e < std::min(share, c.n_expert) && c.n_filled < c.n_slots; ++e) {
                if (slots[e] >= c.n_slots) {
                    const int32_t key = c.make_key(il, e);
                    c.crf[key]      = std::max(1.0f, c.crf[key]);
                    c.last_use[key] = c.clock[il];
                    take_slot(g, il, e, c.victim(il));
                }
            }
            rp_upload(backend, g, l);
        }
    }

    // the ids of the batch for count_seen()
    void read_seen(ggml_backend_t backend, int32_t il, const ggml_tensor * sel) {
        seen_ids & q = seen[il];
        if (q.n == 0) {
            const size_t size = ggml_nbytes(sel);
            if (q.size < size) { // freeing pinned memory waits for all devices: once, with room for larger batches
                q.size = GGML_PAD(size, (size_t) 1 << 20);
                q.buf.reset(ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend)), q.size));
            }
            if (q.done == nullptr) {
                rp_event(backend, 0, &q.done);
            }
            ggml_backend_tensor_get_async(backend, sel, ggml_backend_buffer_get_base(q.buf.get()), 0, size);
            rp_event(backend, 1, &q.done);
            q.n      = ggml_nelements(sel);
            q.n_used = layers[il].n_used;
        }
    }
    std::unordered_map<int32_t, std::vector<int32_t>> maps;
    std::unordered_map<int32_t, uint32_t> maps_next;

    // LLAMA_MOE_CACHE_LEND: slots of a device whose memory the compute buffer has too
    ggml_backend_buffer_t alloc_lend(group & g) {
        using fn_t = ggml_backend_buffer_t (*)(ggml_backend_buffer_type_t, int, const size_t *, const size_t *, void **);
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[g.id].backend));
        const auto fn = (fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_alloc_lend");
        std::vector<size_t> own, all;
        std::vector<void *> p(g.banks.size());
        for (size_t st : g.stride) {
            own.push_back(st*(g.n_slots + g.n_extra));
            all.push_back(st*(g.n_slots + g.n_extra + g.n_lend));
        }
        ggml_backend_buffer_t buf = fn ? fn(g.buft_rp, (int) p.size(), own.data(), all.data(), p.data()) : nullptr;
        if (buf == nullptr) {
            throw std::runtime_error("LLAMA_MOE_CACHE_LEND: no memory");
        }
        for (size_t i = 0; i < p.size(); ++i) {
            ggml_backend_tensor_alloc(buf, g.banks[i], p[i]);
        }
        return buf;
    }

    void repack_init() {
        const char * env = getenv("LLAMA_MOE_CACHE_REPACK");
        if (env == nullptr || atoi(env) == 0) {
            return;
        }
        for (group & g : groups) {
            ggml_backend_dev_t dev = ggml_backend_get_device(devices[g.id].backend);
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            rp_size   = (decltype(rp_size))   ggml_backend_reg_get_proc_address(reg, "ggml_backend_repack_expert_size");
            rp_expert = (decltype(rp_expert)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_repack_expert");
            rp_set    = (decltype(rp_set))    ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_raw_async");
            auto * extra = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
            if (!rp_size || !rp_expert || !rp_set || !extra) {
                return;
            }
            ggml_backend_buffer_type_t * bufts = extra(dev);
            std::vector<size_t> stride;
            for (const ggml_tensor * t : g.ref) {
                stride.push_back(rp_size(t->type, t->ne[0], t->ne[1]));
            }
            if (bufts == nullptr || bufts[0] == nullptr || std::count(stride.begin(), stride.end(), (size_t) 0) > 0) {
                LLAMA_LOG_WARN("%s: the experts of %zu layers are not repacked\n", __func__, g.layers.size());
                continue;
            }
            g.buft_rp = bufts[0];
            g.stride  = stride;
            const char * ex = getenv("LLAMA_MOE_CACHE_EXTRA");
            g.n_extra = std::min<int32_t>(ex ? atoi(ex) : 160, 2*g.ref[0]->ne[2]);
            const char * lend = getenv("LLAMA_MOE_CACHE_LEND");
            g.n_lend = lend ? std::max(0, atoi(lend)) : 0;
        }
    }

    // LLAMA_MOE_CACHE_STORE: a file in shared memory that keeps the repacked experts between runs
    struct store {
        uint8_t * base = nullptr;
        size_t    size = 0;
        void (*unpin)(void *) = nullptr;
        bool (*pin)(void *, size_t) = nullptr;
        std::vector<void *> pinned; // the experts of each tensor
        ~store() {
#if defined(__linux__)
            if (base != nullptr) {
                for (void * p : pinned) {
                    unpin(p);
                }
                munmap(base, size);
            }
#endif
        }
    } rp_store;

    // true if the experts are there already
    bool open_store(const char * path, size_t size, uint64_t key, ggml_backend_reg_t reg) {
#if defined(__linux__)
        const size_t page = 4096, all = size + page; // the last page: the key, a mark for each finished tensor
        const int fd = open(path, O_RDWR | O_CREAT, 0600);
        struct stat st = {};
        if (fd < 0 || fstat(fd, &st) != 0 || ((size_t) st.st_size != all && (ftruncate(fd, 0) != 0 || ftruncate(fd, all) != 0))) {
            throw std::runtime_error(std::string("MoE cache: cannot open ") + path);
        }
        void * p = mmap(nullptr, all, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        if (p == MAP_FAILED) {
            throw std::runtime_error(std::string("MoE cache: cannot map ") + path);
        }
        rp_store.base = (uint8_t *) p;
        rp_store.size = all;
        uint64_t * mark = (uint64_t *) (rp_store.base + size);
        const bool ready = *mark == key;
        if (!ready) {
            memset(mark, 0, page);
            *mark = key;
        }
        rp_store.pin   = (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_register_host_buffer");
        rp_store.unpin = (void (*)(void *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_unregister_host_buffer");
        return ready;
#else
        GGML_UNUSED(path); GGML_UNUSED(size); GGML_UNUSED(key); GGML_UNUSED(reg);
        throw std::runtime_error("LLAMA_MOE_CACHE_STORE is not supported here");
#endif
    }

    // the experts in the layout of the banks, in pinned memory
    void repack_fill(const llama_model & model) {
        const int64_t t0 = ggml_time_us();
        size_t total = 0;
        struct job { ggml_type type; const uint8_t * src; uint8_t * dst; int64_t ne0, ne1; };
        std::vector<job> jobs;
        const char * path = getenv("LLAMA_MOE_CACHE_STORE");
        bool     ready = false; // the marks are valid
        uint8_t * marks = nullptr;
        struct tensor_job { const uint8_t * src; size_t size; size_t first, last; int mark; };
        std::vector<tensor_job> tjobs;
        size_t   used  = 0;
        uint64_t key   = 1469598103934665603ull;
        if (path != nullptr && *path != '\0') {
            size_t size = 0;
            ggml_backend_reg_t reg = nullptr;
            auto mix = [&](uint64_t x) { key = (key ^ x)*1099511628211ull; };
            for (const group & g : groups) {
                if (g.buft_rp == nullptr || g.n_slots == 0) {
                    continue;
                }
                reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[g.id].backend));
                for (int32_t il : g.layers) {
                    const auto experts = llama_moe_cache_layer_experts(model.layers[il]);
                    for (size_t ip = 0; ip < experts.size(); ++ip) {
                        size += GGML_PAD(g.stride[ip]*experts[ip]->ne[2], 4096);
                        mix(il); mix(ip); mix(experts[ip]->type); mix(g.stride[ip]); mix(experts[ip]->ne[2]);
                        for (int64_t e = 0; e < experts[ip]->ne[2]; e += 128) { // tells one model from another
                            uint64_t x[8];
                            memcpy(x, (const uint8_t *) experts[ip]->data + e*experts[ip]->nb[2], sizeof(x));
                            for (uint64_t v : x) {
                                mix(v);
                            }
                        }
                    }
                }
            }
            ready = reg != nullptr && open_store(path, size, key, reg);
            marks = (uint8_t *) rp_store.base + size;
        }
        for (group & g : groups) {
            if (g.buft_rp == nullptr || g.n_slots == 0) {
                continue;
            }
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(devices[g.id].backend));
            for (int32_t il : g.layers) {
                const auto experts = llama_moe_cache_layer_experts(model.layers[il]);
                for (size_t ip = 0; ip < experts.size(); ++ip) {
                    const ggml_tensor * t = experts[ip];
                    const size_t size = g.stride[ip]*t->ne[2];
                    uint8_t * dst = rp_store.base + used;
                    if (rp_store.base != nullptr) {
                        used += GGML_PAD(size, 4096);
                        if (!rp_store.pin(dst, GGML_PAD(size, 4096))) {
                            throw std::runtime_error(format("MoE cache: cannot pin the repacked experts after %.1f GiB", total/1024.0/1024.0/1024.0));
                        }
                        rp_store.pinned.push_back(dst);
                    } else {
                        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, size);
                        if (buf == nullptr) {
                            throw std::runtime_error("no pinned memory for the repacked experts");
                        }
                        rp_bufs.emplace_back(buf);
                        dst = (uint8_t *) ggml_backend_buffer_get_base(buf);
                    }
                    layers[il].host.push_back(dst);
                    const int im = 8 + (int) tjobs.size();
                    GGML_ASSERT(marks == nullptr || im < 4096);
                    tjobs.push_back({ (const uint8_t *) t->data, ggml_nbytes(t), jobs.size(), jobs.size(), im });
                    for (int64_t e = 0; e < t->ne[2] && !(ready && marks && marks[im] == 1); ++e) {
                        jobs.push_back({ t->type, (const uint8_t *) t->data + e*t->nb[2], dst + e*g.stride[ip], t->ne[0], t->ne[1] });
                    }
                    tjobs.back().last = jobs.size();
                    total += size;
                }
            }
        }
        // one thread reads a tensor in one piece, hard disks do not like it otherwise, then all of them repack it
        std::sort(tjobs.begin(), tjobs.end(), [](const tensor_job & a, const tensor_job & b) { return a.src < b.src; });
        for (const tensor_job & tj : tjobs) {
            if (tj.first == tj.last) {
                continue;
            }
#if defined(__linux__)
            const uintptr_t a = (uintptr_t) tj.src & ~(uintptr_t) 4095, b = (uintptr_t) tj.src + tj.size;
            madvise((void *) a, b - a, MADV_SEQUENTIAL);
            volatile uint8_t sink = 0;
            for (uintptr_t p = a; p < b; p += 4096) {
                sink = *(const volatile uint8_t *) p;
            }
            GGML_UNUSED(sink);
#endif
            std::atomic<size_t> next{tj.first};
            std::vector<std::thread> threads;
            for (unsigned i = 0; i < std::max(1u, std::thread::hardware_concurrency()/2); ++i) {
                threads.emplace_back([&]() {
                    for (size_t j; (j = next.fetch_add(1)) < tj.last; ) {
                        rp_expert(jobs[j].type, jobs[j].src, jobs[j].dst, jobs[j].ne0, jobs[j].ne1);
                    }
                });
            }
            for (auto & t : threads) {
                t.join();
            }
            if (marks) {
                marks[tj.mark] = 1;
            }
#if defined(__linux__)
            madvise((void *) a, b - a, MADV_DONTNEED); // file pages, they can be read again
#endif
        }
        LLAMA_LOG_INFO("%s: %.2f GiB of experts repacked in %.1f s\n", __func__, total/1024.0/1024.0/1024.0, (ggml_time_us() - t0)/1e6);
    }

    void rp_upload(ggml_backend_t backend, const group & g, const layer & l, bool side = false, bool copy = false) {
        static const bool noup = getenv("LLAMA_MOE_CACHE_NOUP") != nullptr; // timing only, the results are wrong
        if (noup && side) {
            return;
        }
        for (size_t ip = 0; ip < g.banks.size(); ++ip) {
            const size_t st = g.stride[ip];
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                (side ? rp_side : rp_set)(backend, (uint8_t *) g.banks[ip]->data + fills[i].slot*st, (copy ? l.host2 : l.host)[ip] + fills[i].expert*st, n*st);
                i += n;
            }
        }
    }

    // a large batch: the cached experts stay where they are, the others go to the extra slots.
    // The use of an expert in the batch is the frequency that the cache would have seen token by token
    bool copy_big(ggml_backend_t backend, int32_t il, ggml_tensor * dst, ggml_cgraph * graph) {
        layer & l = layers[il];
        group & g = groups[l.ig];
        const ggml_tensor * sel = nullptr;
        for (int i = 0; i < ggml_graph_n_nodes(graph) && sel == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_MUL_MAT_ID && node->src[3] == dst) {
                sel = node->src[2];
                if (sel->view_src != nullptr && sel->view_src->op == GGML_OP_CONT) { // a part of the batch, see build_moe_parts
                    sel = sel->view_src;
                }
            }
        }
        GGML_ASSERT(sel != nullptr && ggml_is_contiguous(sel));
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            GGML_ASSERT(node != sel && node != sel->view_src);
        }
        if (min_blind > 0) {
            use_zone(g, false);
            if (spread_on && copy_spread(backend, il, sel, dst, graph)) {
                return true;
            }
            if (rp_spread != nullptr) {
                rp_spread(backend, dst->data, nullptr, 0, nullptr);
            }
            if (ggml_nelements(sel) >= min_blind*l.n_used && copy_blind(backend, il, sel, dst)) {
                return true;
            }
            ggml_backend_synchronize(backend);
            count_seen(backend, il, true);
            flows[l.ig].last = 2;
        }
        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);

        moe_cache_lru & c = g.lru;
        if (++c.seen_gen == 0) {
            std::fill(c.seen.begin(), c.seen.end(), 0);
            c.seen_gen = 1;
        }
        count.assign(c.n_expert, 0);
        for (int32_t e : ids) {
            count[e]++;
            c.seen[e] = c.seen_gen;
        }
        int32_t * slots = c.slot_map[il];
        int32_t * big   = (int32_t *) l.slot_big->data;
        std::vector<int32_t> & miss = c.misses;
        miss.clear();
        size_t n_hit = 0;
        for (int32_t e = 0; e < c.n_expert; ++e) {
            if (count[e] == 0) {
                continue;
            }
            const int32_t key = c.make_key(il, e);
            c.use_batch(il, key, count[e], ids.size()/l.n_used);
            if (slots[e] < c.n_slots) {
                c.move(slots[e], c.class_of(key));
                big[e] = slots[e];
                n_hit++;
            } else {
                miss.push_back(e);
            }
        }
        std::sort(miss.begin(), miss.end(), [&](int32_t a, int32_t b) { return count[a] != count[b] ? count[a] > count[b] : a < b; });
        fills.clear();
        std::vector<int32_t> rest;
        const size_t n_must = miss.size() > (size_t) g.n_extra ? miss.size() - g.n_extra : 0;
        for (size_t i = 0; i < miss.size(); ++i) {
            const int32_t e = miss[i], key = c.make_key(il, e);
            if (c.n_filled < c.n_slots || i < n_must || rest.empty()) {
                const int32_t s = c.victim(il), was = c.key_of[s];
                if (was < 0 || i < n_must || c.crf[key] > 2.0f*c.crf[was]) {
                    if (was >= 0) {
                        c.slot_map[c.key_layer(was)][c.key_expert(was)] = c.empty;
                        c.n_cached[c.key_layer(was)]--;
                    } else {
                        c.n_filled++;
                    }
                    c.key_of[s] = key;
                    c.n_cached[il]++;
                    slots[e] = big[e] = s;
                    c.move(s, c.class_of(key));
                    fills.push_back({ e, s });
                    continue;
                }
            }
            rest.push_back(e);
        }
        std::sort(rest.begin(), rest.end());
        for (size_t i = 0; i < rest.size(); ++i) {
            big[rest[i]] = c.n_slots + (int32_t) i;
            fills.push_back({ rest[i], big[rest[i]] });
        }
        std::sort(fills.begin(), fills.end(), [](const moe_cache_lru::fill & a, const moe_cache_lru::fill & b) { return a.expert < b.expert; });
        rp_upload(backend, g, l);
        size_t st = 0;
        for (size_t x : g.stride) {
            st += x;
        }
        stats_large.hits   += n_hit;
        stats_large.misses += fills.size();
        stats_large.bytes  += fills.size()*st;
        ggml_backend_tensor_set_async(backend, dst, big, 0, ggml_nbytes(l.slot_big));
        return true;
    }

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)) {
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            auto experts = llama_moe_cache_layer_experts(model.layers[il]);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts); });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
            }
            it->layers.push_back(il);
            for (const ggml_tensor * t : experts) {
                it->host_bytes         += ggml_nbytes(t);
                devices[id].host_bytes += ggml_nbytes(t);
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        repack_init();

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                res += g.buft_rp ? GGML_PAD(g.stride[ip]*(n_slots + g.n_extra), 4096) : GGML_PAD(g.ref[ip]->nb[2]*(n_slots + n_zero + 1), alignment);
            }
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (const char * env = getenv("LLAMA_MOE_CACHE_SPLIT"); env != nullptr && *env != '\0') { // shares of the devices, in their order
            split_sum = 0.0;
            std::stringstream ss(env);
            std::string x;
            for (device & d : devices) {
                d.split = std::getline(ss, x, ',') && d.host_bytes > 0 ? atof(x.c_str()) : 0.0;
                split_sum += d.split;
            }
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        // small ubatches look up and fill the cache within the graph (see build_lookup), but not with a CPU share (the CPU needs the misses)
        // or Hadamard-folded experts, and the trace needs the selected experts on the host
        // LLAMA_MOE_CACHE_IN_GRAPH=0 keeps the lookup of the host for all ubatches
        const char * env_in_graph = getenv("LLAMA_MOE_CACHE_IN_GRAPH");
        const bool in_graph = n_zero == 0 && trace == nullptr && model.hdmd.rot.empty() && (env_in_graph == nullptr || atoi(env_in_graph) != 0);

        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            const int32_t max_slots = g.layers.size()*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            if (g.buft_rp) {
                // the kernels have 32-bit offsets in a bank
                const int64_t n_max = 0xFFFFFFF0ll/(int64_t) *std::max_element(g.stride.begin(), g.stride.end());
                g.n_lend = (int32_t) std::clamp<int64_t>(n_max - g.n_slots - g.n_extra, 0, g.n_lend);
                g.lru.reserve(g.n_slots + g.n_extra + g.n_lend);
            }
            n_tensors[g.id] += g.ref.size()*(1 + g.layers.size());
            n_tensors_host  += g.layers.size()*((n_zero > 0 ? 3 : 1) + (g.buft_rp ? 1 : 0)); // slot maps and CPU map
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (const ggml_tensor * t : g.ref) {
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.buft_rp ? g.n_slots + g.n_extra + g.n_lend : g.n_slots + n_zero + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                l.experts = llama_moe_cache_layer_experts(model.layers[il]);
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    if (g.buft_rp) {
                        cached = bank;
                    }
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached };
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (g.buft_rp) {
                    l.slot_big = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_big, "moe_cache.slot_big-%d", il);
                    big_of[l.slot_big] = il;
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_big), alignment_host);
                }
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            bool rp = false, plain = false;
            for (const group & g : groups) {
                if (g.id == (int32_t) (&d - devices.data()) && g.n_slots > 0) {
                    (g.buft_rp ? rp : plain) = true;
                    d.buft = g.buft_rp ? g.buft_rp : d.buft;
                }
            }
            if (rp && plain) {
                throw std::runtime_error("LLAMA_MOE_CACHE_REPACK: keep the layers with other expert types on the device");
            }
            d.buf = nullptr;
            for (group & g : groups) {
                if (g.id == (int32_t) (&d - devices.data()) && g.n_lend > 0 && !no_alloc) {
                    d.buf.reset(alloc_lend(g));
                }
            }
            if (!d.buf) {
                d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            }
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = slots;
                    }
                }
            }
        }

        // the state on the device, for the groups that the device can look up: per-expert scales are not in memory that it reads
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            device & d = devices[g.id];
            // on ROCm/HIP, host lookup + SDMA async copy is ~8-9% faster than in-graph split MUL_MAT_ID + side-stream fills
            // on gfx906/gfx1030, so keep in-graph opt-in via LLAMA_MOE_CACHE_IN_GRAPH=1
            const bool rocm_default_off = env_in_graph == nullptr && strncmp(ggml_backend_name(d.backend), "ROCm", 4) == 0;
            if (!in_graph || rocm_default_off || g.n_slots == 0) {
                continue;
            }
            const int64_t n_expert = g.ref[0]->ne[2];
            const int64_t n_layer  = layers.size();
            const int64_t n_log    = max_in_graph*n_expert_used; // selected experts of a lookup
            ggml_context * ctx = (g.dev.ctx = init_ctx(6)).get();
            g.dev.map      = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert, n_layer);
            g.dev.lru      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4*g.n_slots + 2*moe_cache_lru::n_class + 4 + 2*n_log);
            g.dev.crf      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_expert, n_layer);
            g.dev.last_use = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, n_expert, n_layer);
            g.dev.clock    = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_layer + 2);
            g.dev.decay    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, moe_cache_lru::n_decay + moe_cache_lru::n_class);
            for (const auto & [t, name] : { std::pair { g.dev.map, "map" }, { g.dev.lru, "lru" }, { g.dev.crf, "crf" },
                    { g.dev.last_use, "last_use" }, { g.dev.clock, "clock" }, { g.dev.decay, "decay" } }) {
                ggml_format_name(t, "moe_cache.%zu.%s", ig, name);
            }
            if (!supports_in_graph(g)) {
                g.dev = {};
                continue;
            }
            g.dev.buf = llama_memory_bufs::alloc_buf(g.dev.ctx.get(), d.buft, no_alloc, "MoE cache state");
            g.dev.ok  = true;
            if (no_alloc) {
                d.buf_size += ggml_backend_alloc_ctx_tensors_from_buft_size(g.dev.ctx.get(), d.buft);
            } else {
                ggml_backend_buffer_clear(g.dev.buf.get(), 0);
                d.buf_size += ggml_backend_buffer_get_size(g.dev.buf.get());
                const std::vector<float> tables = moe_cache_lru::device_tables();
                ggml_backend_tensor_set(g.dev.decay, tables.data(), 0, ggml_nbytes(g.dev.decay));
            }
            ggml_backend_buffer_set_usage(g.dev.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            LLAMA_LOG_INFO("%s: %zu layers: ubatches of up to %d tokens look up and fill the cache within the graph\n", __func__, g.layers.size(), (int) max_in_graph);
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                }
            }
        }

        if (!no_alloc) {
            if (rp_expert != nullptr) {
                repack_fill(model);
                blind_init();
                one_init();
                spread_init();
            }
            const auto mappings = model.get_mappings();

            // pin the mmap'd host experts that fit in the pin budget so their uploads use fast DMA
            std::map<ggml_backend_reg_t, std::vector<const ggml_tensor *>> reg_experts;
            for (const group & g : groups) {
                if (g.n_slots == 0 || g.buft_rp) {
                    continue;
                }
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[g.id].backend));
                auto & experts = reg_experts[reg];
                for (int32_t il : g.layers) {
                    experts.insert(experts.end(), layers[il].experts.begin(), layers[il].experts.end());
                }
            }
            const size_t mem_before = llama_moe_cache_mem_available();
            size_t newly_pinned = 0;
            for (const auto & [reg, experts] : reg_experts) {
                newly_pinned += pins.pin(model, reg, experts, mappings);
            }

            // when the unpinned mmap'd experts do not fit in the remaining page cache, read them with direct I/O
            // close to the limit the page cache still serves most of the misses after the first batches, so mmap stays faster in decode
            // LLAMA_MOE_CACHE_DIRECT_IO=0/1 turns it off/on
            size_t mapped = 0;
            for (const layer & l : layers) {
                for (const ggml_tensor * t : l.experts) {
                    if (pins.has(t) || !l.host.empty()) {
                        continue;
                    }
                    const uint8_t * data = (const uint8_t *) t->data;
                    for (const auto & m : mappings) {
                        if (data >= (const uint8_t *) m.addr && data + ggml_nbytes(t) <= (const uint8_t *) m.addr + m.size) {
                            mapped += ggml_nbytes(t);
                            break;
                        }
                    }
                }
            }
            if (mapped > 0) {
                const char * env_direct_io = getenv("LLAMA_MOE_CACHE_DIRECT_IO");
                const size_t mem_after     = llama_moe_cache_mem_available();
                size_t mem_avail = mem_after;
                if (mem_after > 0) {
                    // on Windows WDDM, cudaHostRegister defers locking pages until first GPU use
                    const size_t dropped  = mem_before > mem_after ? mem_before - mem_after : 0;
                    const size_t deferred = newly_pinned > dropped ? newly_pinned - dropped : 0;
                    mem_avail = mem_after > deferred ? mem_after - deferred : 0;
                }
                bool direct_io = mem_after > 0 && (double) mapped > 1.2*(double) mem_avail;
                if (env_direct_io != nullptr && *env_direct_io != '\0') {
                    direct_io = atoi(env_direct_io) != 0;
                }
                LLAMA_LOG_INFO("%s: %.2f GiB of %smmap'd host experts, %.2f GiB of memory available, direct I/O %s%s\n", __func__,
                    mapped/1024.0/1024.0/1024.0, pins.empty() ? "" : "unpinned ", mem_avail/1024.0/1024.0/1024.0, direct_io ? "on" : "off",
                    env_direct_io != nullptr && *env_direct_io != '\0' ? " (LLAMA_MOE_CACHE_DIRECT_IO)" : "");
                if (direct_io) {
                    std::vector<ggml_backend_t> cache_backends;
                    for (const device & d : devices) {
                        if (d.host_bytes > 0) {
                            cache_backends.push_back(d.backend);
                        }
                    }
                    reader = std::make_unique<moe_cache_reader>(model, cache_backends);
                    if (reader->stages.empty()) {
                        reader.reset();
                    }
                }
            }
        }
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    ~impl() {
        if (set_iface) {
            set_iface(nullptr);
        }
        host.reset();
        for (group & g : groups) {
            download(g);
        }
        log_stats();
        free_copies();
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    // the lookup of the selected experts of a layer of group g in the state on the device, which the device updates: I32 [n_ids, 4]
    // the slot of each selected expert, the expert to copy to that slot (-1 if it is cached),
    // the slots of the cached experts (-1 for the others) and the slots of the copied experts (-1 for the others)
    ggml_tensor * build_assign(ggml_context * ctx, const group & g, int32_t il, ggml_tensor * ids) const {
        ggml_tensor * args[] = { ids, g.dev.map, g.dev.lru, g.dev.crf, g.dev.last_use, g.dev.clock, g.dev.decay };
        ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, ggml_nelements(ids), 4, 1, 1, args, 7, nullptr, 1, const_cast<char *>("ggml_internal_cache_assign"));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 0] = il;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 1] = g.n_slots;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = moe_cache_lru::n_class;
        return res;
    }

    // the part of build_assign that the slots do not need (the lists of the cached experts, the clock, the counters), in place on the lists
    ggml_tensor * build_book(ggml_context * ctx, const group & g, int32_t il, ggml_tensor * assign) const {
        ggml_tensor * args[] = { assign, g.dev.crf, g.dev.last_use, g.dev.clock, g.dev.decay };
        ggml_tensor * res = ggml_custom_inplace(ctx, g.dev.lru, args, 5, nullptr, 1, const_cast<char *>("ggml_internal_cache_book"));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 0] = il;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 1] = g.n_slots;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = moe_cache_lru::n_class;
        return res;
    }

    // the device copies the experts that build_assign found missing from the host memory of w to the cached experts of w
    // the result is assign, in place: a matmul that takes its slots from the result follows the copy
    ggml_tensor * build_fill(ggml_context * ctx, const ggml_tensor * w, ggml_tensor * cached, ggml_tensor * assign) const {
        ggml_tensor * res = ggml_custom_inplace(ctx, assign, &cached, 1, nullptr, 1, const_cast<char *>("ggml_internal_cache_fill"));
        const int64_t addr = (intptr_t) w->data;
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 2; // the experts are the rows
        return res;
    }

    // true if the device of group g computes the lookup and reads the host experts of all its layers
    bool supports_in_graph(const group & g) const {
        size_t n_tensors = 4;
        for (int32_t il : g.layers) {
            n_tensors += layers[il].experts.size();
        }
        ggml_init_params params = {
            /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx(ggml_init(params));
        if (!ctx) {
            return false;
        }
        ggml_backend_t backend = devices[g.id].backend;

        // the fill op reads the host experts at their host address (none if the model has no data), so they must be in host memory of the device
        ggml_backend_buffer_type_t buft_host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
        if (buft_host == nullptr) {
            return false;
        }

        ggml_tensor * ids    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_expert_used, 1);
        ggml_tensor * assign = build_assign(ctx.get(), g, g.layers.front(), ids);
        if (!ggml_backend_supports_op(backend, assign) || !ggml_backend_supports_op(backend, build_book(ctx.get(), g, g.layers.front(), assign))) {
            return false;
        }
        for (int32_t il : g.layers) {
            for (ggml_tensor * w : layers[il].experts) {
                if (ggml_backend_buffer_get_type(w->buffer) != buft_host ||
                        !ggml_backend_supports_op(backend, build_fill(ctx.get(), w, bindings.at(w).cached, assign))) {
                    return false;
                }
            }
        }
        return true;
    }

    // copy the state of the cache of group g from the host to the device, if the host changed it
    void upload(group & g) {
        if (g.dev.host_newer) {
            ggml_backend_synchronize(devices[g.id].backend);

            const moe_cache_lru & lru = g.lru;

            std::vector<int32_t> map(ggml_nelements(g.dev.map), -1);
            for (int32_t il : g.layers) {
                for (int32_t e = 0; e < lru.n_expert; ++e) {
                    const int32_t s = lru.slot_map[il][e];
                    map[lru.make_key(il, e)] = s < g.n_slots ? s : -1;
                }
            }

            // in the order of the lru tensor, its log is empty
            std::vector<int32_t> lists(ggml_nelements(g.dev.lru), 0);
            int32_t * p = lists.data();
            p = std::copy(lru.key_of.begin(),  lru.key_of.end(),  p);
            p = std::copy(lru.prev.begin(),    lru.prev.end(),    p);
            p = std::copy(lru.next.begin(),    lru.next.end(),    p);
            p = std::copy(lru.list_of.begin(), lru.list_of.end(), p);
            p = std::copy(std::begin(lru.head), std::end(lru.head), p);
            p = std::copy(std::begin(lru.tail), std::end(lru.tail), p);
            *p = lru.n_filled;

            ggml_backend_tensor_set(g.dev.map,      map.data(),          0, ggml_nbytes(g.dev.map));
            ggml_backend_tensor_set(g.dev.lru,      lists.data(),        0, ggml_nbytes(g.dev.lru));
            ggml_backend_tensor_set(g.dev.crf,      lru.crf.data(),      0, ggml_nbytes(g.dev.crf));
            ggml_backend_tensor_set(g.dev.last_use, lru.last_use.data(), 0, ggml_nbytes(g.dev.last_use));
            ggml_backend_tensor_set(g.dev.clock,    lru.clock.data(),    0, lru.clock.size()*sizeof(int64_t));

            g.dev.host_newer = false;
        }
        g.dev.dev_newer = true;
    }

    // copy the state of the cache of group g from the device to the host, if the device changed it
    void download(group & g) {
        if (!g.dev.dev_newer) {
            return;
        }
        ggml_backend_synchronize(devices[g.id].backend);

        moe_cache_lru & lru = g.lru;

        std::vector<int32_t> map(ggml_nelements(g.dev.map));
        std::vector<int32_t> lists(ggml_nelements(g.dev.lru));
        int64_t counts[2];
        ggml_backend_tensor_get(g.dev.map,      map.data(),          0, ggml_nbytes(g.dev.map));
        ggml_backend_tensor_get(g.dev.lru,      lists.data(),        0, ggml_nbytes(g.dev.lru));
        ggml_backend_tensor_get(g.dev.crf,      lru.crf.data(),      0, ggml_nbytes(g.dev.crf));
        ggml_backend_tensor_get(g.dev.last_use, lru.last_use.data(), 0, ggml_nbytes(g.dev.last_use));
        ggml_backend_tensor_get(g.dev.clock,    lru.clock.data(),    0, lru.clock.size()*sizeof(int64_t));
        ggml_backend_tensor_get(g.dev.clock,    counts,              lru.clock.size()*sizeof(int64_t), sizeof(counts));

        for (int32_t il : g.layers) {
            for (int32_t e = 0; e < lru.n_expert; ++e) {
                const int32_t s = map[lru.make_key(il, e)];
                lru.slot_map[il][e] = s >= 0 ? s : lru.empty;
            }
        }
        const int32_t * p = lists.data();
        for (std::vector<int32_t> * v : { &lru.key_of, &lru.prev, &lru.next }) {
            std::copy(p, p + g.n_slots, v->begin());
            p += g.n_slots;
        }
        for (int32_t i = 0; i < g.n_slots; ++i) {
            lru.list_of[i] = (int8_t) *p++;
        }
        for (int32_t * v : { lru.head, lru.tail }) {
            std::copy(p, p + moe_cache_lru::n_class, v);
            p += moe_cache_lru::n_class;
        }
        lru.n_filled = *p;

        // the lookups within the graph are of small ubatches
        size_t expert_bytes = 0;
        for (const ggml_tensor * t : g.ref) {
            expert_bytes += t->nb[2];
        }
        stats_small.hits   += counts[0] - g.dev.counts[0];
        stats_small.misses += counts[1] - g.dev.counts[1];
        stats_small.bytes  += (counts[1] - g.dev.counts[1])*expert_bytes;
        g.dev.counts[0] = counts[0];
        g.dev.counts[1] = counts[1];
        g.dev.dev_newer = false;
    }

    // before a graph is computed, the side that looks up the layers of a group in it gets the state of the cache
    struct input : public llm_graph_input_i {
        input(impl * cache, int32_t ig, bool in_graph) : cache(cache), ig(ig), in_graph(in_graph) {}

        void set_input(const llama_ubatch * ubatch) override {
            GGML_UNUSED(ubatch);
            if (in_graph) {
                cache->upload(cache->groups[ig]);
            } else {
                cache->download(cache->groups[ig]);
            }
        }

        bool can_reuse(const llm_graph_params & params) override {
            GGML_UNUSED(params);
            return true;
        }

        impl * cache;
        int32_t ig;
        bool in_graph;
    };

    // true if the graph g looks up the experts of the layers of group ig within the graph
    // by the size of the ubatch, which all the layers of a graph share (the last layer can have fewer tokens)
    // not with an eval callback: it can stop the graph between the lookup and the copies
    bool lookup_in_graph(const llm_graph_context & g, int32_t ig) const {
        const group & grp = groups[ig];
        const int64_t n_tokens = g.ubatch.n_tokens;
        return grp.dev.ok && g.cparams.cb_eval == nullptr && n_tokens >= 1 && n_tokens <= max_in_graph &&
            std::min<int64_t>(n_tokens*n_expert_used, grp.lru.n_expert) <= grp.n_slots;
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > (groups[l.ig].buft_rp ? max_small : max_batch) || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }
        // a graph that looks up this group on the device: the host does not know the cache
        if (g.dev.dev_newer) {
            return 0;
        }

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto ib = big_of.find(src);
        if (ib != big_of.end() || layer_of.count(src) > 0) {
            one_settle();
        }
        if (ib != big_of.end()) {
            return copy_big(backend, ib->second, dst, graph);
        }
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);

        // no layer of the group is looked up on the device in this graph (see lookup_in_graph), and the host has the state of the cache (see input)
        GGML_ASSERT(!g.dev.dev_newer);
        g.dev.host_newer = true;

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        // if they are selected on another backend (e.g. the loop passes of inkling2_loop), sel is the copy made by the scheduler before this callback
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        // a copy of the 1D ids has no source to read the shape from
        const int32_t n_used = l.n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const int64_t n_tokens = ggml_nelements(sel)/n_used;

        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);

        use_zone(g, true);
        count_seen(backend, il, true);

        if (trace != nullptr) {
            write_trace(il, n_used);
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        if (!g.lru.plan(il, ids.data(), ids.size(), n_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        size_t bytes = 0;
        if (g.buft_rp) {
            rp_upload(backend, g, l);
            for (size_t st : g.stride) {
                bytes += fills.size()*st;
            }
        }
        for (size_t ip = 0; ip < l.experts.size() && !g.buft_rp; ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            const bool use_reader    = reader && !pins.has(w);
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                const uint8_t * src = (const uint8_t *) w->data + fills[i].expert*expert_size;
                if (use_reader) {
                    uploads.push_back({ bank, fills[i].slot*expert_size, src, n*expert_size });
                } else {
                    ggml_backend_tensor_set_async(backend, bank, src, fills[i].slot*expert_size, n*expert_size);
                }
                bytes += n*expert_size;
                i += n;
            }
        }

        if (!uploads.empty()) {
            reader->upload(backend, uploads);
            uploads.clear();
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;

        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));

        return true;
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        if (min_blind > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: uploads before the ids: %zu layers, %zu had to wait\n", n_blind, n_waited);
        }
        log("ubatch  > 8", stats_large);
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
        if (reader) {
            LLAMA_LOG_INFO("llama_moe_cache: direct I/O: %.2f MiB read%s\n", reader->bytes/1024.0/1024.0, reader->ok ? "" : ", disabled after a failed read");
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share)) {
}

void llama_moe_cache::set_spread(ggml_backend_sched_t sched, int64_t n_tokens) {
    pimpl->set_spread(sched, n_tokens);
}

void llama_moe_cache::set_single(bool on) {
    pimpl->set_single(on);
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    // the side that looks up the layers of the group in this graph, each graph that reads its experts sets it
    const int32_t ig = il >= 0 && il < (int32_t) pimpl->layers.size() ? pimpl->layers[il].ig : -1;
    const bool in_graph = ig >= 0 && pimpl->lookup_in_graph(g, ig);
    if (ig >= 0 && pimpl->groups[ig].dev.ok) {
        g.res->add_input(std::make_unique<impl::input>(pimpl.get(), ig, in_graph));
    }

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    if (ig >= 0 && pimpl->layers[il].slot_tab && g.n_tokens == 1 && selected_experts->ne[1] == 1 && cpu_part) {
        // the table is on the device, the graph is not split. The regular kernels call one_lookup() when they get here
        ggml_tensor * ids   = ggml_reshape_1d(ctx0, ggml_is_contiguous(selected_experts) ? selected_experts : ggml_cont(ctx0, selected_experts), selected_experts->ne[0]);
        ggml_tensor * slots = ggml_get_rows(ctx0, pimpl->layers[il].slot_tab, ids);
        const int32_t mark = GGML_CUDA_MOE_LOOKUP;
        memcpy(slots->op_params, &mark, sizeof(mark));
        ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
        g.cb(slots, "ffn_moe_slots", il);
        ggml_build_forward_expand(g.gf, slots);
        return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], 1), nullptr };
    }

    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    if (ig >= 0 && pimpl->groups[ig].buft_rp && selected_experts->ne[1] > impl::max_small) {
        llama_moe_cache_lookup res;
        res.il      = il;
        res.slots   = ggml_is_contiguous(selected_experts) ? selected_experts : ggml_cont(ctx0, selected_experts);
        res.slot_of = pimpl->layers[il].slot_big;
        pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];
        ggml_build_forward_expand(g.gf, res.slots);
        return res;
    }
    ggml_tensor * slot_map = pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        return {};
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w);
        if (experts == nullptr) {
            return {};
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * b = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        if (!ggml_backend_supports_op(pimpl->backend(il), ggml_mul_mat_id(ctx0, experts, b, selected_experts))) {
            return {};
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }

    if (in_graph) {
        // the device looks up the slots and copies the missing experts from host memory: no split, the host does not read the selected experts
        ggml_tensor * assign = pimpl->build_assign(ctx0, pimpl->groups[ig], il, ids);
        if (!ggml_backend_supports_op(pimpl->backend(il), assign)) {
            return {};
        }
        ggml_backend_sched_set_tensor_backend(g.sched, assign, pimpl->backend(il));
        g.cb(assign, "ffn_moe_slots", il);

        // the copies, each passes the lookup on: a matmul that takes its slots from the last one follows them all
        ggml_tensor * filled = assign;
        for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
            if (w == nullptr) {
                continue;
            }
            filled = pimpl->build_fill(ctx0, w, pimpl->get_experts(w), filled);
            ggml_backend_sched_set_tensor_backend(g.sched, filled, pimpl->backend(il));
        }

        // add the copies now, so that the matmuls of the experts follow each other in the graph as they do with a slot map
        ggml_build_forward_expand(g.gf, filled);

        ggml_tensor * book = pimpl->build_book(ctx0, pimpl->groups[ig], il, assign);
        ggml_backend_sched_set_tensor_backend(g.sched, book, pimpl->backend(il));
        ggml_build_forward_expand(g.gf, book);

        auto plane = [&](ggml_tensor * lookup, int k) {
            return ggml_view_2d(ctx0, lookup, selected_experts->ne[0], selected_experts->ne[1], selected_experts->ne[0]*sizeof(int32_t), k*lookup->nb[1]);
        };

        // two passes: the cached experts are computed while the missing ones are copied, then the copied ones
        // the rows of the experts that a pass skips must be zero: a bias would make them count for the input scale of the down projection,
        // and a LoRA adds its delta for all the selected experts
        const bool two_pass = !layer.biases && g.loras->empty();

        llama_moe_cache_lookup res;
        res.il    = il;
        res.slots = two_pass ? plane(assign, 2) : plane(filled, 0);
        if (two_pass) {
            res.slots_miss = plane(filled, 3);
        }

        return res;
    }

    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return {};
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const {
    GGML_ASSERT(lookup.slots != nullptr);

    g.moe_slot_of = lookup.slot_of;
    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    g.moe_slot_of = nullptr;
    if (lookup.slots_miss != nullptr) {
        // the cached experts first, so that they are computed while the missing ones are copied, each pass gives zero for the other experts
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.slots_miss, true, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return experts;
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

bool llama_moe_cache::upload_experts(const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size) {
    if (!pimpl->reader || pimpl->pins.has(w)) {
        return false;
    }
    pimpl->uploads.push_back({ dst, offset, (const uint8_t *) w->data + offset, size });
    return true;
}

void llama_moe_cache::flush_uploads(ggml_backend_t backend) {
    if (!pimpl->uploads.empty()) {
        pimpl->reader->upload(backend, pimpl->uploads);
        pimpl->uploads.clear();
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    if (pimpl->reader) {
        for (const auto & [backend, st] : pimpl->reader->stages) {
            res[ggml_backend_buffer_get_type(st.buf.get())] += ggml_backend_buffer_get_size(st.buf.get());
        }
    }
    return res;
}
