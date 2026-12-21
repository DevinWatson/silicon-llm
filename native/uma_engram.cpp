#include "state_cell.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

// Pillar 4 & Climb 3 (CPU/SLC Co-Execution):
//   1. `UmaEngramTable`: 128-byte StateCell128-aligned O(1) Multi-Order (2/3/4/5-gram) Corpus Table
//   2. `SessionTreeDrafter`: Zero-leakage Two-Tier Live-Session Suffix Index (14..2-gram O(1) chain)
//      + StateCell128 Corpus Backoff Best-First Speculative Candidate Tree Builder (< 2.5 us/tree).

namespace {

inline uint64_t hash_ngram(const int32_t* toks, int n, uint32_t order_tag) {
    uint64_t h = 0x243F6A8885A308D3ULL ^ (uint64_t(order_tag) * 0x9E3779B97F4A7C15ULL);
    for (int i = 0; i < n; ++i) {
        h ^= uint64_t(uint32_t(toks[i]) + 1u) * 0xBF58476D1CE4E5B9ULL;
        h = codec_mix64(h);
    }
    return h ? h : 1ULL;
}

inline uint32_t hash_2gram_fast(int32_t a, int32_t b) {
    uint64_t h = (uint64_t(uint32_t(a)) * 0x9E3779B97F4A7C15ULL) ^
                 (uint64_t(uint32_t(b) + 0x517CC1B7u) * 0xBF58476D1CE4E5B9ULL);
    h ^= (h >> 29);
    return uint32_t(h);
}

}  // namespace

struct UmaEngramTable {
    uint32_t capacity_mask = 0;
    std::vector<StateCell128> table;

    explicit UmaEngramTable(uint32_t pow2_slots) {
        uint32_t cap = 1u;
        while (cap < pow2_slots) cap <<= 1u;
        capacity_mask = cap - 1u;
        table.assign(cap, StateCell128{});
    }

    void insert_context(uint64_t key_hash, int32_t next_tok) {
        uint32_t idx = uint32_t(key_hash) & capacity_mask;
        for (uint32_t probe = 0; probe < 8u; ++probe) {
            StateCell128& cell = table[(idx + probe) & capacity_mask];
            if (cell.header == 0ULL) {
                cell.header = key_hash;
                cell.edges[0] = 1u;
                for (int k = 0; k < 8; ++k) {
                    cell.bits[k] = 0xFFFFFFFFu;
                    cell.bits[8 + k] = 0u;
                }
                cell.bits[0] = uint32_t(next_tok);
                cell.bits[8] = 1u;
                return;
            }
            if (cell.header == key_hash) {
                cell.edges[0] += 1u;
                int empty_k = -1;
                int min_k = 0;
                uint32_t min_c = cell.bits[8];
                for (int k = 0; k < 8; ++k) {
                    if (int32_t(cell.bits[k]) == next_tok) {
                        cell.bits[8 + k] += 1u;
                        return;
                    }
                    if (cell.bits[k] == 0xFFFFFFFFu && empty_k < 0) {
                        empty_k = k;
                    }
                    if (cell.bits[8 + k] < min_c) {
                        min_c = cell.bits[8 + k];
                        min_k = k;
                    }
                }
                if (empty_k >= 0) {
                    cell.bits[empty_k] = uint32_t(next_tok);
                    cell.bits[8 + empty_k] = 1u;
                } else if (min_c <= 1u) {
                    cell.bits[min_k] = uint32_t(next_tok);
                    cell.bits[8 + min_k] = min_c + 1u;
                }
                return;
            }
        }
    }

    void ingest_corpus(const int32_t* tokens, int n_tokens) {
        for (int i = 1; i < n_tokens; ++i) {
            const int32_t nxt = tokens[i];
            insert_context(hash_ngram(tokens + i - 1, 1, 1u), nxt);
            if (i >= 2) insert_context(hash_ngram(tokens + i - 2, 2, 2u), nxt);
            if (i >= 3) insert_context(hash_ngram(tokens + i - 3, 3, 3u), nxt);
            if (i >= 4) insert_context(hash_ngram(tokens + i - 4, 4, 4u), nxt);
        }
    }

    const StateCell128* find_cell(uint64_t key_hash) const {
        uint32_t idx = uint32_t(key_hash) & capacity_mask;
        for (uint32_t probe = 0; probe < 8u; ++probe) {
            const StateCell128& cell = table[(idx + probe) & capacity_mask];
            if (cell.header == key_hash) return &cell;
            if (cell.header == 0ULL) return nullptr;
        }
        return nullptr;
    }

    int query_candidates(const int32_t* prefix, int prefix_len, int32_t* out_ids8, float* out_probs8) const {
        if (prefix_len <= 0) return 0;
        struct Cand { int32_t id; float score; };
        std::array<Cand, 32> pool{};
        int n_pool = 0;

        auto accumulate = [&](const StateCell128* cell, float weight) {
            if (!cell || cell->edges[0] == 0u) return;
            const float denom = float(cell->edges[0]) + 1.5f;
            for (int k = 0; k < 8; ++k) {
                const int32_t tid = int32_t(cell->bits[k]);
                const uint32_t cnt = cell->bits[8 + k];
                if (tid < 0 || cnt == 0u) continue;
                const float p = weight * (float(cnt) / denom);
                bool merged = false;
                for (int m = 0; m < n_pool; ++m) {
                    if (pool[m].id == tid) {
                        pool[m].score += p;
                        merged = true;
                        break;
                    }
                }
                if (!merged && n_pool < 32) {
                    pool[n_pool++] = {tid, p};
                }
            }
        };

        if (prefix_len >= 4) {
            accumulate(find_cell(hash_ngram(prefix + prefix_len - 4, 4, 4u)), 0.50f);
            accumulate(find_cell(hash_ngram(prefix + prefix_len - 3, 3, 3u)), 0.28f);
            accumulate(find_cell(hash_ngram(prefix + prefix_len - 2, 2, 2u)), 0.15f);
            accumulate(find_cell(hash_ngram(prefix + prefix_len - 1, 1, 1u)), 0.07f);
        } else {
            if (prefix_len >= 3) accumulate(find_cell(hash_ngram(prefix + prefix_len - 3, 3, 3u)), 0.62f);
            if (prefix_len >= 2) accumulate(find_cell(hash_ngram(prefix + prefix_len - 2, 2, 2u)), 0.28f);
            accumulate(find_cell(hash_ngram(prefix + prefix_len - 1, 1, 1u)), 0.10f);
        }

        std::sort(pool.begin(), pool.begin() + n_pool, [](const Cand& a, const Cand& b) {
            return a.score > b.score;
        });

        const int take = std::min(8, n_pool);
        for (int i = 0; i < take; ++i) {
            out_ids8[i] = pool[i].id;
            out_probs8[i] = pool[i].score;
        }
        return take;
    }
};

struct SessionTreeDrafter {
    static constexpr uint32_t BUCKET_MASK = 16383u;
    static constexpr uint32_t RADIX_SEEN_MASK = 4095u;
    const UmaEngramTable* corpus_prior = nullptr;
    std::vector<int32_t> session_toks;
    std::vector<int32_t> prev_link;
    std::array<int32_t, BUCKET_MASK + 1u> head2;
    // Also chain 1-gram occurrences so even 1-token in-context matches work when 2-gram misses!
    std::vector<int32_t> prev_link1;
    std::array<int32_t, BUCKET_MASK + 1u> head1;

    // v5.0 Radix-Global Cross-Request Page Engram Bank (persists across reset_session!)
    // Allows P-core CPU speculative tree drafting (<2 us) from shared/evicted 16-token Radix pages!
    UmaEngramTable radix_global{65536u};
    std::array<uint64_t, RADIX_SEEN_MASK + 1u> radix_page_hashes{};
    uint64_t radix_pages_ingested = 0ULL;

    explicit SessionTreeDrafter(const UmaEngramTable* prior) : corpus_prior(prior) {
        session_toks.reserve(8192);
        prev_link.reserve(8192);
        prev_link1.reserve(8192);
        radix_page_hashes.fill(0ULL);
        reset_session();
    }

    int ingest_radix_page(const int32_t* page_toks, int n_toks) {
        if (!page_toks || n_toks < 2) return 0;
        uint64_t h = 0x517CC1B727220A95ULL ^ uint64_t(n_toks);
        for (int i = 0; i < n_toks; ++i) {
            h = codec_mix64(h ^ (uint64_t(uint32_t(page_toks[i]) + 1u) * 0x9E3779B97F4A7C15ULL));
        }
        if (h == 0ULL) h = 1ULL;
        const uint32_t slot = uint32_t(h) & RADIX_SEEN_MASK;
        if (radix_page_hashes[slot] == h) return 0; // already ingested
        radix_page_hashes[slot] = h;
        radix_global.ingest_corpus(page_toks, n_toks);
        ++radix_pages_ingested;
        return 1;
    }

    void reset_session() {
        session_toks.clear();
        prev_link.clear();
        prev_link1.clear();
        head2.fill(-1);
        head1.fill(-1);
    }

    void append_tokens(const int32_t* toks, int n) {
        for (int i = 0; i < n; ++i) {
            const int pos = int(session_toks.size());
            const int32_t t = toks[i];
            session_toks.push_back(t);

            const uint32_t b1 = uint32_t(t * 2654435761u) & BUCKET_MASK;
            prev_link1.push_back(head1[b1]);
            head1[b1] = pos;

            if (pos >= 1) {
                const uint32_t b2 = hash_2gram_fast(session_toks[pos - 1], t) & BUCKET_MASK;
                prev_link.push_back(head2[b2]);
                head2[b2] = pos;
            } else {
                prev_link.push_back(-1);
            }
        }
    }

    struct Cand { int32_t id; float score; };

    int query_two_tier(
        const int32_t* ctx,
        int ctx_len,
        Cand* out_cands,
        int max_out,
        int* out_best_match_len = nullptr
    ) const {
        if (ctx_len <= 0) return 0;
        std::array<Cand, 24> sess_pool{};
        int n_sess = 0;
        float total_sess = 0.0f;
        const int s_len = int(session_toks.size());

        auto add_sess = [&](int32_t tid, float w) {
            total_sess += w;
            for (int m = 0; m < n_sess; ++m) {
                if (sess_pool[m].id == tid) {
                    sess_pool[m].score += w;
                    return;
                }
            }
            if (n_sess < 24) {
                sess_pool[n_sess++] = {tid, w};
            }
        };

        // 1. Walk 2-gram chain for exact 2..14-token suffix matches in live session context!
        const bool long_ctx = (s_len > 512);
        int best_match_len = 0;
        int m2_hits = 0;
        if (ctx_len >= 2 && s_len >= 3) {
            const uint32_t b2 = hash_2gram_fast(ctx[ctx_len - 2], ctx[ctx_len - 1]) & BUCKET_MASK;
            int pos = head2[b2];
            int steps = 0;
            while (pos >= 1 && steps < 48) {
                if (pos + 1 < s_len &&
                    session_toks[pos] == ctx[ctx_len - 1] &&
                    session_toks[pos - 1] == ctx[ctx_len - 2]) {
                    int m = 2;
                    const int max_m = std::min({14, ctx_len, pos + 1});
                    while (m < max_m && session_toks[pos - m] == ctx[ctx_len - 1 - m]) {
                        ++m;
                    }
                    if (m > best_match_len) best_match_len = m;
                    if (long_ctx && m == 2 && m2_hits >= 4) {
                        pos = prev_link[pos];
                        ++steps;
                        continue;
                    }
                    if (m == 2) ++m2_hits;

                    float base_w = long_ctx ? 0.20f : 0.45f;
                    if (m >= 6) base_w = long_ctx ? 9.0f : 7.5f;
                    else if (m == 5) base_w = long_ctx ? 5.6f : 4.8f;
                    else if (m == 4) base_w = long_ctx ? 3.2f : 2.8f;
                    else if (m == 3) base_w = 1.45f;
                    const float recency = 1.0f + 0.35f / (1.0f + 0.008f * float(s_len - pos));
                    add_sess(session_toks[pos + 1], base_w * recency);
                    ++steps;
                }
                pos = prev_link[pos];
            }
        }

        // 2. If no >=2-gram match in session, check 1-gram in-context continuations
        if (n_sess == 0 && s_len >= 2) {
            const int32_t last_t = ctx[ctx_len - 1];
            const uint32_t b1 = uint32_t(last_t * 2654435761u) & BUCKET_MASK;
            int pos = head1[b1];
            int steps = 0;
            const int max_1g = long_ctx ? 16 : 24;
            const float w_1g = long_ctx ? 0.12f : 0.22f;
            while (pos >= 0 && steps < max_1g) {
                if (pos + 1 < s_len && session_toks[pos] == last_t) {
                    if (best_match_len < 1) best_match_len = 1;
                    add_sess(session_toks[pos + 1], w_1g);
                    ++steps;
                }
                pos = prev_link1[pos];
            }
        }

        std::array<Cand, 32> merged{};
        int n_merged = 0;
        float sess_mix = 0.0f;
        if (!long_ctx) {
            sess_mix = (total_sess > 0.0f) ? (total_sess / (total_sess + 0.35f)) : 0.0f;
        } else {
            sess_mix = 0.10f;
            if (best_match_len >= 6) sess_mix = 0.96f;
            else if (best_match_len == 5) sess_mix = 0.92f;
            else if (best_match_len == 4) sess_mix = 0.80f;
            else if (best_match_len == 3) sess_mix = 0.58f;
            else if (best_match_len == 2) sess_mix = 0.22f;
        }
        const float corp_mix = 1.0f - sess_mix;

        if (n_sess > 0) {
            const float smooth = (!long_ctx || best_match_len >= 5) ? 0.25f : 0.85f;
            const float denom = total_sess + smooth;
            for (int i = 0; i < n_sess; ++i) {
                merged[n_merged++] = {sess_pool[i].id, sess_mix * (sess_pool[i].score / denom)};
            }
        }

        const int q_len = std::min(ctx_len, 4);
        const int32_t* q_sfx = ctx + (ctx_len - q_len);
        if (radix_pages_ingested > 0ULL) {
            int32_t r_ids[8];
            float r_probs[8];
            const int nr = radix_global.query_candidates(q_sfx, q_len, r_ids, r_probs);
            // Boost exact deterministic Radix-page 4-gram continuations so multi-token suffix chains
            // extend cleanly to M=6..14 tokens across cross-request resets!
            const float eff_radix = (n_sess == 0) ? 0.95f : (0.65f * corp_mix);
            const float boost = (nr == 1 && r_probs[0] >= 0.35f) ? (0.88f / std::max(r_probs[0], 1e-4f)) : 1.0f;
            for (int i = 0; i < nr; ++i) {
                const float p = std::min(0.95f, eff_radix * r_probs[i] * boost);
                if (best_match_len < 3 && p >= 0.45f) best_match_len = 3;
                bool found = false;
                for (int m = 0; m < n_merged; ++m) {
                    if (merged[m].id == r_ids[i]) {
                        merged[m].score += p;
                        found = true;
                        break;
                    }
                }
                if (!found && n_merged < 32) {
                    merged[n_merged++] = {r_ids[i], p};
                }
            }
        }

        if (corpus_prior) {
            int32_t c_ids[8];
            float c_probs[8];
            const int nc = corpus_prior->query_candidates(q_sfx, q_len, c_ids, c_probs);
            const float eff_corp = (n_sess == 0) ? 1.0f : corp_mix;
            for (int i = 0; i < nc; ++i) {
                const float p = eff_corp * c_probs[i];
                bool found = false;
                for (int m = 0; m < n_merged; ++m) {
                    if (merged[m].id == c_ids[i]) {
                        merged[m].score += p;
                        found = true;
                        break;
                    }
                }
                if (!found && n_merged < 32) {
                    merged[n_merged++] = {c_ids[i], p};
                }
            }
        }

        std::sort(merged.begin(), merged.begin() + n_merged, [](const Cand& a, const Cand& b) {
            return a.score > b.score;
        });
        const int take = std::min(max_out, n_merged);
        for (int i = 0; i < take; ++i) {
            out_cands[i] = merged[i];
        }
        if (out_best_match_len) {
            *out_best_match_len = best_match_len;
        }
        return take;
    }

    int build_tree(
        int32_t root_tok,
        int max_nodes,
        int max_depth,
        int max_branch,
        float min_cum_prob,
        float min_branch_prob,
        int32_t* out_tokens,
        int32_t* out_parents,
        int32_t* out_depths
    ) const {
        if (max_nodes <= 0) return 0;
        max_nodes = std::min(max_nodes, 32);
        max_depth = std::min(max_depth, 10);

        int32_t raw_tok[32];
        int32_t raw_par[32];
        int32_t raw_dep[32];
        raw_tok[0] = root_tok;
        raw_par[0] = -1;
        raw_dep[0] = 0;
        int n_nodes = 1;
        if (max_nodes == 1 || max_depth <= 0) {
            out_tokens[0] = root_tok;
            out_parents[0] = -1;
            out_depths[0] = 0;
            return 1;
        }

        struct Edge {
            int32_t parent;
            int32_t tok;
            int32_t depth;
            float cum_prob;
        };
        std::array<Edge, 96> frontier{};
        int n_front = 0;

        auto expand_node = [&](int node_idx, float node_cum_prob) {
            const int d = raw_dep[node_idx];
            if (d >= max_depth) return;

            int32_t chain[12];
            int c_len = 0;
            int cur = node_idx;
            while (cur >= 0 && c_len < 12) {
                chain[c_len++] = raw_tok[cur];
                cur = raw_par[cur];
            }
            int32_t ctx_buf[16];
            int ctx_len = 0;
            const int s_len = int(session_toks.size());
            const int prefix_avail = (s_len > 0 && session_toks[s_len - 1] == root_tok) ? (s_len - 1) : s_len;
            const int need_pre = std::max(0, 14 - c_len);
            const int take_pre = std::min(need_pre, prefix_avail);
            for (int i = prefix_avail - take_pre; i < prefix_avail; ++i) {
                ctx_buf[ctx_len++] = session_toks[i];
            }
            for (int i = c_len - 1; i >= 0; --i) {
                ctx_buf[ctx_len++] = chain[i];
            }

            Cand cands[4];
            const int lim_b = (node_idx == 0) ? std::min(max_branch, 4) : std::min(max_branch, 3);
            const int nc = query_two_tier(ctx_buf, ctx_len, cands, std::max(1, lim_b));
            for (int i = 0; i < nc; ++i) {
                const float cp = node_cum_prob * cands[i].score;
                const float req = (i == 0) ? min_cum_prob : min_branch_prob;
                if (cp >= req && n_front < 96) {
                    frontier[n_front++] = {node_idx, cands[i].id, d + 1, cp};
                }
            }
        };

        expand_node(0, 1.0f);

        while (n_nodes < max_nodes && n_front > 0) {
            int best_i = 0;
            for (int i = 1; i < n_front; ++i) {
                if (frontier[i].cum_prob > frontier[best_i].cum_prob) {
                    best_i = i;
                }
            }
            const Edge best = frontier[best_i];
            frontier[best_i] = frontier[--n_front];
            if (best.cum_prob < min_cum_prob) break;

            const int u = n_nodes++;
            raw_tok[u] = best.tok;
            raw_par[u] = best.parent;
            raw_dep[u] = best.depth;

            expand_node(u, best.cum_prob);
        }

        // Reorder topologically so the greedy primary path is ALWAYS contiguous `[0, 1, ..., P-1]`,
        // eliminating `mx.take` KV gathers whenever any prefix of the primary path wins!
        bool on_prim[32] = {false};
        int old_to_new[32];
        int new_n = 0;
        int cur_p = 0;
        while (cur_p >= 0) {
            on_prim[cur_p] = true;
            old_to_new[cur_p] = new_n;
            out_tokens[new_n] = raw_tok[cur_p];
            out_parents[new_n] = (cur_p == 0) ? -1 : (new_n - 1);
            out_depths[new_n] = raw_dep[cur_p];
            ++new_n;

            int first_child = -1;
            for (int v = cur_p + 1; v < n_nodes; ++v) {
                if (raw_par[v] == cur_p) {
                    first_child = v;
                    break;
                }
            }
            cur_p = first_child;
        }

        for (int u = 1; u < n_nodes; ++u) {
            if (!on_prim[u]) {
                old_to_new[u] = new_n;
                out_tokens[new_n] = raw_tok[u];
                out_parents[new_n] = old_to_new[raw_par[u]];
                out_depths[new_n] = raw_dep[u];
                ++new_n;
            }
        }
        return new_n;
    }
};

extern "C" {

UmaEngramTable* engram_create(uint32_t pow2_slots) {
    return new UmaEngramTable(pow2_slots);
}

void engram_destroy(UmaEngramTable* t) {
    delete t;
}

void engram_ingest(UmaEngramTable* t, const int32_t* tokens, int n_tokens) {
    if (t && tokens && n_tokens > 1) t->ingest_corpus(tokens, n_tokens);
}

int engram_query(const UmaEngramTable* t, const int32_t* prefix, int prefix_len,
                 int32_t* out_ids8, float* out_probs8) {
    if (!t || !prefix || !out_ids8 || !out_probs8) return 0;
    return t->query_candidates(prefix, prefix_len, out_ids8, out_probs8);
}

int engram_bytes(const UmaEngramTable* t) {
    return t ? int(t->table.size() * sizeof(StateCell128)) : 0;
}

int engram_occupied(const UmaEngramTable* t) {
    if (!t) return 0;
    int occ = 0;
    for (const auto& c : t->table) {
        if (c.header != 0ULL) ++occ;
    }
    return occ;
}

// --- Two-Tier Session Suffix + StateCell128 Speculative Tree Drafter API ---

SessionTreeDrafter* drafter_create(const UmaEngramTable* corpus_prior) {
    return new SessionTreeDrafter(corpus_prior);
}

void drafter_destroy(SessionTreeDrafter* d) {
    delete d;
}

void drafter_reset_session(SessionTreeDrafter* d) {
    if (d) d->reset_session();
}

void drafter_append_tokens(SessionTreeDrafter* d, const int32_t* toks, int n_toks) {
    if (d && toks && n_toks > 0) d->append_tokens(toks, n_toks);
}

void drafter_probe_root(
    const SessionTreeDrafter* d,
    int32_t root_tok,
    int* out_best_match_len,
    float* out_top_prob
) {
    if (!d) {
        if (out_best_match_len) *out_best_match_len = 0;
        if (out_top_prob) *out_top_prob = 0.0f;
        return;
    }
    int32_t ctx_buf[16];
    int ctx_len = 0;
    const int s_len = int(d->session_toks.size());
    const int prefix_avail = (s_len > 0 && d->session_toks[s_len - 1] == root_tok) ? (s_len - 1) : s_len;
    const int take_pre = std::min(13, prefix_avail);
    for (int i = prefix_avail - take_pre; i < prefix_avail; ++i) {
        ctx_buf[ctx_len++] = d->session_toks[i];
    }
    ctx_buf[ctx_len++] = root_tok;

    SessionTreeDrafter::Cand cands[2];
    int best_m = 0;
    const int nc = d->query_two_tier(ctx_buf, ctx_len, cands, 1, &best_m);
    if (out_best_match_len) *out_best_match_len = best_m;
    if (out_top_prob) *out_top_prob = (nc > 0) ? cands[0].score : 0.0f;
}

int drafter_build_tree(
    const SessionTreeDrafter* d,
    int32_t root_tok,
    int max_nodes,
    int max_depth,
    int max_branch,
    float min_cum_prob,
    float min_branch_prob,
    int32_t* out_tokens,
    int32_t* out_parents,
    int32_t* out_depths
) {
    if (!d || !out_tokens || !out_parents || !out_depths) return 0;
    return d->build_tree(
        root_tok, max_nodes, max_depth, max_branch, min_cum_prob, min_branch_prob,
        out_tokens, out_parents, out_depths
    );
}

void drafter_build_batch_chains(
    SessionTreeDrafter** drafters,
    const int32_t* root_toks,
    int batch_size,
    int chain_len,
    int32_t* out_tokens_bk
) {
    if (!drafters || !root_toks || !out_tokens_bk || batch_size <= 0 || chain_len <= 0) return;
    for (int b = 0; b < batch_size; ++b) {
        const SessionTreeDrafter* d = drafters[b];
        int32_t* row = out_tokens_bk + b * chain_len;
        row[0] = root_toks[b];
        if (!d || chain_len == 1) {
            for (int k = 1; k < chain_len; ++k) row[k] = row[0];
            continue;
        }
        int32_t ctx_buf[24];
        int ctx_len = 0;
        const int s_len = int(d->session_toks.size());
        const int prefix_avail = (s_len > 0 && d->session_toks[s_len - 1] == root_toks[b]) ? (s_len - 1) : s_len;
        const int take_pre = std::min(13, prefix_avail);
        for (int i = prefix_avail - take_pre; i < prefix_avail; ++i) {
            ctx_buf[ctx_len++] = d->session_toks[i];
        }
        ctx_buf[ctx_len++] = root_toks[b];

        for (int k = 1; k < chain_len; ++k) {
            SessionTreeDrafter::Cand cands[2];
            const int q_start = std::max(0, ctx_len - 14);
            const int nc = d->query_two_tier(ctx_buf + q_start, ctx_len - q_start, cands, 1);
            const int32_t pred = (nc > 0) ? cands[0].id : row[k - 1];
            row[k] = pred;
            if (ctx_len < 24) {
                ctx_buf[ctx_len++] = pred;
            }
        }
    }
}

// --- v5.0 Radix-Global Cross-Request Page Engram + M=12..16 Speculative Tree API ---

int uma_session_ingest_radix_page(SessionTreeDrafter* d, const int32_t* page_toks, int n_toks) {
    if (!d || !page_toks || n_toks < 2) return 0;
    return d->ingest_radix_page(page_toks, n_toks);
}

int uma_session_radix_pages_count(const SessionTreeDrafter* d) {
    return d ? int(d->radix_pages_ingested) : 0;
}

int uma_session_draft_tree_ex(
    const SessionTreeDrafter* d,
    int32_t root_tok,
    int max_nodes,
    int max_depth,
    int max_branch,
    float min_cum_prob,
    float min_branch_prob,
    int32_t* out_tokens,
    int32_t* out_parents,
    int32_t* out_depths,
    int* out_best_match_len,
    float* out_top_prob
) {
    if (!d || !out_tokens || !out_parents || !out_depths) return 0;
    drafter_probe_root(d, root_tok, out_best_match_len, out_top_prob);
    return d->build_tree(
        root_tok, max_nodes, max_depth, max_branch, min_cum_prob, min_branch_prob,
        out_tokens, out_parents, out_depths
    );
}

}  // extern "C"
