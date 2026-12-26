#pragma once

#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <vector>

// Guesses the next tokens of a text: what followed the longest earlier match of its last tokens
class common_lookahead {
public:
    // tokens: the text so far, out: up to n_max guesses
    void guess(const std::vector<llama_token> & tokens, size_t n_max, size_t n_match_min, std::vector<llama_token> & out) {
        update(tokens);
        out.clear();

        const size_t n = text.size();
        size_t best = 0, best_len = 0;
        for (int k = 1; k >= 0 && best_len < n_gram[0]; k--) {
            if (n < n_gram[k]) {
                continue;
            }
            int32_t c = last[k][hash(k, n)];
            for (int i = 0; i < n_cand && c > 0; i++, c = prev[k][c]) {
                size_t len = 0;
                while (len < 32 && len < (size_t) c && text[c - 1 - len] == text[n - 1 - len]) {
                    len++;
                }
                if (len > best_len) {
                    best     = c;
                    best_len = len;
                }
            }
        }
        if (best_len >= std::max<size_t>(n_match_min, 1)) {
            for (size_t i = 0; i < n_max; i++) {
                const size_t      p = best + i;
                const llama_token t = p < n ? text[p] : out[p - n];
                if (t < 0) {
                    break;
                }
                out.push_back(t);
            }
        }
        n_match = best_len;
        first = out.empty() ? LLAMA_TOKEN_NULL : out[0];
        n_all++;
        n_guess += !out.empty();
    }

    void reset_stats() { n_all = n_guess = n_right = 0; first = LLAMA_TOKEN_NULL; }

    size_t   n_match = 0; // tokens in front of the last guess that match
    uint64_t n_all = 0, n_guess = 0, n_right = 0; // calls, with a guess, with a right first guess

private:
    static constexpr int    n_bits    = 17;
    static constexpr int    n_cand    = 24;
    static constexpr size_t n_gram[2] = { 2, 5 };

    std::vector<llama_token> text;
    std::vector<int32_t>     last[2]; // by hash: end of the last n-gram
    std::vector<int32_t>     prev[2]; // by end: the n-gram with the same hash before it
    size_t                   n_known = 0;            // ends up to here are in the lists
    llama_token              first = LLAMA_TOKEN_NULL;

    // n-gram that ends in front of position e
    uint32_t hash(int k, size_t e) const {
        uint64_t h = 0;
        for (size_t i = e - n_gram[k]; i < e; i++) {
            h = (h ^ (uint32_t) text[i])*0x9E3779B97F4A7C15ull;
            h ^= h >> 32;
        }
        return (uint32_t) (h >> (64 - n_bits - 8)) & ((1u << n_bits) - 1);
    }

    void insert(size_t e) {
        for (int k = 0; k < 2; k++) {
            if (prev[k].size() <= e) {
                prev[k].resize(e + 1 + e/4, 0);
            }
            if (e >= n_gram[k]) {
                int32_t & l = last[k][hash(k, e)];
                prev[k][e] = l;
                l = (int32_t) e;
            }
        }
    }

    void update(const std::vector<llama_token> & tokens) {
        if (last[0].empty()) {
            last[0].assign(1u << n_bits, 0);
            last[1].assign(1u << n_bits, 0);
        }
        const size_t n = tokens.size();
        if (n == text.size() + 1) {
            n_right += first >= 0 && first == tokens.back();
            text.push_back(tokens.back());
        } else { // not a plain append: the text may have changed
            const size_t n_same = std::mismatch(text.begin(), text.begin() + std::min(text.size(), n), tokens.begin()).first - text.begin();
            for (; n_known > 0 && n_known >= std::min(n_same + 1, n); n_known--) {
                for (int k = 0; k < 2; k++) {
                    if (n_known >= n_gram[k]) {
                        last[k][hash(k, n_known)] = prev[k][n_known];
                    }
                }
            }
            text.assign(tokens.begin(), tokens.end());
        }
        while (n_known + 1 < n) { // not the last one, it is what guess() looks for
            insert(++n_known);
        }
    }
};
