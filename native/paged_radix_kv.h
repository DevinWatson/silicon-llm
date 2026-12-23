#ifndef SILICON_LLM_PAGED_RADIX_KV_H
#define SILICON_LLM_PAGED_RADIX_KV_H

// SiliconLLM v5.0 — Native C++20 16-Token Paged-Radix KV Pool Manager
// Features:
//   - Fixed 16-token physical pages backed by pre-allocated MLX/Metal slabs
//     (FP16/BF16 or 3.765x DoubleKV PolarQuant).
//   - Lock-safe pool operations with per-page atomic `ref_count` and radix `pin_count`.
//   - O(1) Copy-on-Write `kv_fork(parent_seq_id, k)` with ZERO tensor copies.
//   - O(1)-per-page radix prefix pinning, exact-token verification, and LRU leaf eviction.
//   - Exact block_table[B, max_pages] and seq_lens[B] packing for paged SDPA.

#include "state_cell.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace silicon {

struct PagedCopyOp {
    int32_t src_page;
    int32_t dst_page;
    int32_t valid_tokens;
};

struct PagedWriteSlot {
    int32_t page_id;
    int32_t slot_offset;
    int32_t count;
    int32_t src_offset;
};

struct PagedPoolStats {
    int32_t num_pages;
    int32_t page_size;
    int32_t free_pages;
    int32_t used_pages;
    int32_t pinned_pages;
    int32_t active_seqs;
    int64_t total_forks;
    int64_t total_cow_copies;
    int64_t total_evictions;
    int64_t total_prefix_hits;
};

class PagedRadixPool {
public:
    static constexpr int32_t PAGE_SIZE = 16;

    struct PageSlot {
        std::atomic<int32_t> ref_count{0};
        std::atomic<uint32_t> pin_count{0};
        int32_t filled_tokens{0};
        uint64_t radix_hash{0};
        uint64_t last_access{0};
        bool has_quest_bounds{false};
        int32_t quest_head_dim{0};
        std::array<float, 256> k_min{};
        std::array<float, 256> k_max{};

        PageSlot() = default;
        PageSlot(const PageSlot& other)
            : ref_count(other.ref_count.load(std::memory_order_relaxed)),
              pin_count(other.pin_count.load(std::memory_order_relaxed)),
              filled_tokens(other.filled_tokens),
              radix_hash(other.radix_hash),
              last_access(other.last_access),
              has_quest_bounds(other.has_quest_bounds),
              quest_head_dim(other.quest_head_dim),
              k_min(other.k_min),
              k_max(other.k_max) {}
    };

    struct SequenceState {
        int32_t seq_id{0};
        bool active{false};
        int32_t seq_len{0};
        std::vector<int32_t> page_table;
    };

    struct RadixPageEntry {
        uint64_t block_hash{0};
        uint64_t parent_hash{0};
        int32_t page_id{-1};
        int32_t child_count{0};
        uint64_t last_access{0};
        std::array<int32_t, PAGE_SIZE> tokens{};
    };

    explicit PagedRadixPool(int32_t num_pages)
        : num_pages_(std::max(1, num_pages)),
          pages_(static_cast<size_t>(std::max(1, num_pages))) {
        free_list_.reserve(static_cast<size_t>(num_pages_));
        for (int32_t pid = num_pages_ - 1; pid >= 0; --pid) {
            free_list_.push_back(pid);
        }
    }

    int32_t num_pages() const { return num_pages_; }
    static constexpr int32_t page_size() { return PAGE_SIZE; }

    static inline uint64_t hash_page_block(uint64_t parent_hash, const int32_t* toks) {
        uint64_t h = parent_hash ^ 0x243F6A8885A308D3ULL;
        for (int32_t i = 0; i < PAGE_SIZE; ++i) {
            h ^= (uint64_t(uint32_t(toks[i])) + 0x9E3779B97F4A7C15ULL + uint64_t(i) * 1315423911ULL);
            h = codec_mix64(h);
        }
        return h ? h : 1ULL;
    }

    int32_t allocate_seq() {
        std::lock_guard<std::mutex> lk(mu_);
        int32_t sid = next_seq_id_++;
        SequenceState st;
        st.seq_id = sid;
        st.active = true;
        st.seq_len = 0;
        seqs_.emplace(sid, std::move(st));
        return sid;
    }

    bool free_seq(int32_t seq_id) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = seqs_.find(seq_id);
        if (it == seqs_.end() || !it->second.active) return false;
        for (int32_t pid : it->second.page_table) {
            release_page_locked(pid);
        }
        seqs_.erase(it);
        return true;
    }

    int32_t seq_len(int32_t seq_id) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = seqs_.find(seq_id);
        if (it == seqs_.end() || !it->second.active) return -1;
        return it->second.seq_len;
    }

    int32_t page_ref_count(int32_t page_id) const {
        if (page_id < 0 || page_id >= num_pages_) return -1;
        return pages_[static_cast<size_t>(page_id)].ref_count.load(std::memory_order_acquire);
    }

    uint32_t page_pin_count(int32_t page_id) const {
        if (page_id < 0 || page_id >= num_pages_) return 0;
        return pages_[static_cast<size_t>(page_id)].pin_count.load(std::memory_order_acquire);
    }

    // O(1) Copy-on-Write fork: clones parent page_table to `k` new child sequences and
    // atomically increments ref_count on every shared page with ZERO tensor copies.
    int32_t kv_fork(int32_t parent_seq_id, int32_t k, int32_t* out_child_seq_ids) {
        if (k <= 0 || out_child_seq_ids == nullptr) return 0;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = seqs_.find(parent_seq_id);
        if (it == seqs_.end() || !it->second.active) return -1;

        const std::vector<int32_t> parent_pages = it->second.page_table;
        const int32_t parent_len = it->second.seq_len;

        const uint64_t ts = ++clock_;
        for (int32_t pid : parent_pages) {
            pages_[static_cast<size_t>(pid)].ref_count.fetch_add(k, std::memory_order_acq_rel);
            pages_[static_cast<size_t>(pid)].last_access = ts;
        }

        for (int32_t c = 0; c < k; ++c) {
            int32_t cid = next_seq_id_++;
            SequenceState child;
            child.seq_id = cid;
            child.active = true;
            child.seq_len = parent_len;
            child.page_table = parent_pages;
            seqs_.emplace(cid, std::move(child));
            out_child_seq_ids[c] = cid;
        }
        total_forks_ += k;
        return k;
    }

    // Reserve `num_new_tokens` for `seq_id`.
    // Performs lazy Copy-on-Write ONLY on a partially filled tail page when `ref_count > 1`.
    // Full shared prefix pages are NEVER copied!
    int32_t reserve_append(
        int32_t seq_id,
        int32_t num_new_tokens,
        PagedCopyOp* out_cow_ops,
        int32_t max_cow_ops,
        int32_t* out_num_cow,
        PagedWriteSlot* out_write_slots,
        int32_t max_write_slots,
        int32_t* out_num_writes
    ) {
        if (out_num_cow) *out_num_cow = 0;
        if (out_num_writes) *out_num_writes = 0;
        if (num_new_tokens <= 0) return 0;

        std::lock_guard<std::mutex> lk(mu_);
        auto it = seqs_.find(seq_id);
        if (it == seqs_.end() || !it->second.active) return -1;
        SequenceState& seq = it->second;

        int32_t n_cow = 0;
        int32_t n_writes = 0;
        int32_t rem = num_new_tokens;
        int32_t src_off = 0;

        // 1. Handle partial tail page (CoW if shared, else append in-place)
        int32_t tail_used = seq.seq_len % PAGE_SIZE;
        if (tail_used > 0) {
            int32_t cur_pid = seq.page_table.back();
            PageSlot& slot = pages_[static_cast<size_t>(cur_pid)];
            if (slot.ref_count.load(std::memory_order_acquire) > 1) {
                int32_t fresh_pid = alloc_page_locked();
                if (fresh_pid < 0) return -2;  // Out of pages
                pages_[static_cast<size_t>(fresh_pid)].filled_tokens = tail_used;
                pages_[static_cast<size_t>(fresh_pid)].last_access = ++clock_;
                release_page_locked(cur_pid);
                seq.page_table.back() = fresh_pid;
                if (out_cow_ops && n_cow < max_cow_ops) {
                    out_cow_ops[n_cow] = PagedCopyOp{cur_pid, fresh_pid, tail_used};
                }
                ++n_cow;
                ++total_cow_copies_;
                cur_pid = fresh_pid;
            }
            int32_t take = std::min(rem, PAGE_SIZE - tail_used);
            if (out_write_slots && n_writes < max_write_slots) {
                out_write_slots[n_writes] = PagedWriteSlot{cur_pid, tail_used, take, src_off};
            }
            ++n_writes;
            pages_[static_cast<size_t>(cur_pid)].filled_tokens = tail_used + take;
            pages_[static_cast<size_t>(cur_pid)].last_access = ++clock_;
            seq.seq_len += take;
            rem -= take;
            src_off += take;
        }

        // 2. Allocate fresh full/partial pages for remaining tokens
        while (rem > 0) {
            int32_t pid = alloc_page_locked();
            if (pid < 0) return -2;
            int32_t take = std::min(rem, PAGE_SIZE);
            pages_[static_cast<size_t>(pid)].filled_tokens = take;
            pages_[static_cast<size_t>(pid)].last_access = ++clock_;
            seq.page_table.push_back(pid);
            if (out_write_slots && n_writes < max_write_slots) {
                out_write_slots[n_writes] = PagedWriteSlot{pid, 0, take, src_off};
            }
            ++n_writes;
            seq.seq_len += take;
            rem -= take;
            src_off += take;
        }

        if (out_num_cow) *out_num_cow = n_cow;
        if (out_num_writes) *out_num_writes = n_writes;
        return 0;
    }

    // Trim `seq_id` back to `new_len` tokens (e.g., speculative reject rollback).
    int32_t trim_seq(int32_t seq_id, int32_t new_len) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = seqs_.find(seq_id);
        if (it == seqs_.end() || !it->second.active) return -1;
        SequenceState& seq = it->second;
        if (new_len < 0 || new_len > seq.seq_len) return -1;
        int32_t keep_pages = (new_len + PAGE_SIZE - 1) / PAGE_SIZE;
        while (static_cast<int32_t>(seq.page_table.size()) > keep_pages) {
            release_page_locked(seq.page_table.back());
            seq.page_table.pop_back();
        }
        seq.seq_len = new_len;
        if (!seq.page_table.empty()) {
            int32_t tail_pid = seq.page_table.back();
            if (pages_[static_cast<size_t>(tail_pid)].ref_count.load(std::memory_order_acquire) == 1) {
                int32_t rem = new_len % PAGE_SIZE;
                pages_[static_cast<size_t>(tail_pid)].filled_tokens = (rem == 0) ? PAGE_SIZE : rem;
            }
        }
        return 0;
    }

    // Pin all full 16-token pages of `seq_id` into the radix prefix index (O(1) per page, 0 copies!).
    // Returns number of full pages now pinned for this prefix.
    int32_t pin_prefix(int32_t seq_id, const int32_t* tokens, int32_t n_tokens) {
        if (!tokens || n_tokens < PAGE_SIZE) return 0;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = seqs_.find(seq_id);
        if (it == seqs_.end() || !it->second.active) return -1;
        SequenceState& seq = it->second;

        int32_t full_pages = std::min(n_tokens, seq.seq_len) / PAGE_SIZE;
        uint64_t parent_hash = 0ULL;
        int32_t pinned_count = 0;
        const uint64_t ts = ++clock_;

        for (int32_t p = 0; p < full_pages; ++p) {
            const int32_t* block_toks = tokens + p * PAGE_SIZE;
            uint64_t h = hash_page_block(parent_hash, block_toks);
            auto rit = radix_index_.find(h);
            if (rit != radix_index_.end()) {
                // Verify exact token equality to guard against hash collisions
                if (std::memcmp(rit->second.tokens.data(), block_toks, PAGE_SIZE * sizeof(int32_t)) == 0 &&
                    rit->second.parent_hash == parent_hash) {
                    rit->second.last_access = ts;
                    pages_[static_cast<size_t>(rit->second.page_id)].last_access = ts;
                    // Deduplicate seq's page table onto canonical pinned page if distinct
                    if (seq.page_table[static_cast<size_t>(p)] != rit->second.page_id) {
                        int32_t old_pid = seq.page_table[static_cast<size_t>(p)];
                        int32_t canon_pid = rit->second.page_id;
                        pages_[static_cast<size_t>(canon_pid)].ref_count.fetch_add(1, std::memory_order_acq_rel);
                        seq.page_table[static_cast<size_t>(p)] = canon_pid;
                        release_page_locked(old_pid);
                    }
                    ++pinned_count;
                    parent_hash = h;
                    continue;
                }
                // Hash collision with different tokens: stop extending chain cleanly
                break;
            }

            int32_t pid = seq.page_table[static_cast<size_t>(p)];
            PageSlot& slot = pages_[static_cast<size_t>(pid)];
            if (slot.pin_count.load(std::memory_order_acquire) > 0 && slot.radix_hash != h) {
                // Already pinned under a different prefix hash; stop safely
                break;
            }
            RadixPageEntry entry;
            entry.block_hash = h;
            entry.parent_hash = parent_hash;
            entry.page_id = pid;
            entry.child_count = 0;
            entry.last_access = ts;
            std::memcpy(entry.tokens.data(), block_toks, PAGE_SIZE * sizeof(int32_t));

            if (parent_hash != 0ULL) {
                auto pit = radix_index_.find(parent_hash);
                if (pit != radix_index_.end()) {
                    pit->second.child_count += 1;
                }
            }
            radix_index_.emplace(h, entry);
            slot.pin_count.fetch_add(1u, std::memory_order_acq_rel);
            slot.ref_count.fetch_add(1, std::memory_order_acq_rel);
            slot.radix_hash = h;
            slot.last_access = ts;
            ++pinned_count;
            parent_hash = h;
        }
        return pinned_count;
    }

    // Match longest cached 16-token page prefix (leaving at least 1 token if leave_one_token=true).
    int32_t match_prefix_pages(
        const int32_t* tokens,
        int32_t n_tokens,
        bool leave_one_token,
        int32_t* out_page_ids,
        int32_t max_pages
    ) {
        if (!tokens || n_tokens < PAGE_SIZE || !out_page_ids || max_pages <= 0) return 0;
        int32_t usable_tokens = leave_one_token ? (n_tokens - 1) : n_tokens;
        int32_t full_pages = std::min(usable_tokens / PAGE_SIZE, max_pages);
        if (full_pages <= 0) return 0;

        std::lock_guard<std::mutex> lk(mu_);
        uint64_t parent_hash = 0ULL;
        int32_t matched = 0;
        const uint64_t ts = ++clock_;

        for (int32_t p = 0; p < full_pages; ++p) {
            const int32_t* block_toks = tokens + p * PAGE_SIZE;
            uint64_t h = hash_page_block(parent_hash, block_toks);
            auto it = radix_index_.find(h);
            if (it == radix_index_.end()) break;
            if (it->second.parent_hash != parent_hash) break;
            if (std::memcmp(it->second.tokens.data(), block_toks, PAGE_SIZE * sizeof(int32_t)) != 0) break;

            it->second.last_access = ts;
            pages_[static_cast<size_t>(it->second.page_id)].last_access = ts;
            out_page_ids[matched++] = it->second.page_id;
            parent_hash = h;
        }
        if (matched > 0) {
            total_prefix_hits_ += matched;
        }
        return matched;
    }

    // Attach matched pinned prefix pages directly to an empty sequence (O(n_pages), ZERO copies!).
    int32_t attach_prefix_pages(int32_t seq_id, const int32_t* page_ids, int32_t n_pages) {
        if (!page_ids || n_pages < 0) return -1;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = seqs_.find(seq_id);
        if (it == seqs_.end() || !it->second.active) return -1;
        SequenceState& seq = it->second;
        if (!seq.page_table.empty() || seq.seq_len != 0) return -2;

        const uint64_t ts = ++clock_;
        seq.page_table.reserve(static_cast<size_t>(n_pages));
        for (int32_t i = 0; i < n_pages; ++i) {
            int32_t pid = page_ids[i];
            if (pid < 0 || pid >= num_pages_) return -3;
            pages_[static_cast<size_t>(pid)].ref_count.fetch_add(1, std::memory_order_acq_rel);
            pages_[static_cast<size_t>(pid)].last_access = ts;
            seq.page_table.push_back(pid);
        }
        seq.seq_len = n_pages * PAGE_SIZE;
        return seq.seq_len;
    }

    // Pack block_table[B, max_pages_per_seq] and seq_lens[B] for batched paged attention.
    int32_t fill_block_table(
        const int32_t* seq_ids,
        int32_t batch_size,
        int32_t* out_block_table,
        int32_t max_pages_per_seq,
        int32_t* out_seq_lens
    ) const {
        if (!seq_ids || batch_size <= 0 || !out_block_table || !out_seq_lens) return -1;
        std::lock_guard<std::mutex> lk(mu_);
        int32_t max_used = 0;
        for (int32_t b = 0; b < batch_size; ++b) {
            auto it = seqs_.find(seq_ids[b]);
            if (it == seqs_.end() || !it->second.active) return -1;
            const SequenceState& seq = it->second;
            out_seq_lens[b] = seq.seq_len;
            int32_t np = static_cast<int32_t>(seq.page_table.size());
            if (np > max_pages_per_seq) return -2;
            if (np > max_used) max_used = np;
            int32_t* row = out_block_table + static_cast<size_t>(b) * static_cast<size_t>(max_pages_per_seq);
            for (int32_t p = 0; p < np; ++p) row[p] = seq.page_table[static_cast<size_t>(p)];
            for (int32_t p = np; p < max_pages_per_seq; ++p) row[p] = 0;
        }
        return max_used;
    }

    int32_t get_seq_pages(int32_t seq_id, int32_t* out_pages, int32_t max_pages) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = seqs_.find(seq_id);
        if (it == seqs_.end() || !it->second.active) return -1;
        int32_t np = static_cast<int32_t>(it->second.page_table.size());
        int32_t take = std::min(np, max_pages);
        for (int32_t i = 0; i < take; ++i) out_pages[i] = it->second.page_table[static_cast<size_t>(i)];
        return np;
    }

    // Quest (2024/2026) Page-Level Bounding-Box Metadata Update:
    // Stores per-channel min/max key bounds `k_min[d], k_max[d]` for `page_id` (up to head_dim <= 256).
    int32_t update_page_quest_bounds(
        int32_t page_id,
        const float* k_min_ptr,
        const float* k_max_ptr,
        int32_t head_dim
    ) {
        if (page_id < 0 || page_id >= num_pages_ || !k_min_ptr || !k_max_ptr) return -1;
        if (head_dim <= 0 || head_dim > 256) return -2;
        std::lock_guard<std::mutex> lk(mu_);
        PageSlot& slot = pages_[static_cast<size_t>(page_id)];
        slot.quest_head_dim = head_dim;
        std::memcpy(slot.k_min.data(), k_min_ptr, static_cast<size_t>(head_dim) * sizeof(float));
        std::memcpy(slot.k_max.data(), k_max_ptr, static_cast<size_t>(head_dim) * sizeof(float));
        slot.has_quest_bounds = true;
        return 0;
    }

    // Quest Query-Aware Sub-Linear Page Criticality Selector:
    // Always retains `sink_pages` prefix pages + `recent_pages` tail pages, and scores interior
    // pages by exact upper-bound inner product `sum_d max(q_d * k_min_d, q_d * k_max_d)` to pick
    // up to `budget_pages` pages in original causal page order.
    int32_t quest_select_pages(
        int32_t seq_id,
        const float* q_ptr,
        int32_t head_dim,
        int32_t sink_pages,
        int32_t recent_pages,
        int32_t budget_pages,
        int32_t* out_page_ids
    ) const {
        if (!q_ptr || !out_page_ids || head_dim <= 0 || head_dim > 256 || budget_pages <= 0) return -1;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = seqs_.find(seq_id);
        if (it == seqs_.end() || !it->second.active) return -1;
        const auto& pt = it->second.page_table;
        const int32_t np = static_cast<int32_t>(pt.size());
        if (np <= budget_pages) {
            for (int32_t i = 0; i < np; ++i) out_page_ids[i] = pt[static_cast<size_t>(i)];
            return np;
        }

        const int32_t keep_sink = std::clamp(sink_pages, 0, budget_pages);
        const int32_t keep_recent = std::clamp(recent_pages, 0, budget_pages - keep_sink);
        const int32_t mid_budget = budget_pages - keep_sink - keep_recent;
        const int32_t mid_start = keep_sink;
        const int32_t mid_end = np - keep_recent;

        int32_t out_idx = 0;
        for (int32_t i = 0; i < keep_sink; ++i) {
            out_page_ids[out_idx++] = pt[static_cast<size_t>(i)];
        }

        if (mid_budget > 0 && mid_end > mid_start) {
            std::vector<std::pair<float, int32_t>> scored;
            scored.reserve(static_cast<size_t>(mid_end - mid_start));
            for (int32_t idx = mid_start; idx < mid_end; ++idx) {
                int32_t pid = pt[static_cast<size_t>(idx)];
                const PageSlot& slot = pages_[static_cast<size_t>(pid)];
                float score = 0.0f;
                if (slot.has_quest_bounds && slot.quest_head_dim >= head_dim) {
                    const float* kmin = slot.k_min.data();
                    const float* kmax = slot.k_max.data();
                    for (int32_t d = 0; d < head_dim; ++d) {
                        float a = q_ptr[d] * kmin[d];
                        float b = q_ptr[d] * kmax[d];
                        score += (a > b) ? a : b;
                    }
                } else {
                    score = 1e6f - static_cast<float>(mid_end - idx);
                }
                scored.emplace_back(score, idx);
            }
            const int32_t take_mid = std::min(mid_budget, static_cast<int32_t>(scored.size()));
            std::nth_element(
                scored.begin(),
                scored.begin() + take_mid,
                scored.end(),
                [](const auto& lhs, const auto& rhs) { return lhs.first > rhs.first; }
            );
            std::vector<int32_t> chosen_indices;
            chosen_indices.reserve(static_cast<size_t>(take_mid));
            for (int32_t k = 0; k < take_mid; ++k) {
                chosen_indices.push_back(scored[static_cast<size_t>(k)].second);
            }
            std::sort(chosen_indices.begin(), chosen_indices.end());
            for (int32_t idx : chosen_indices) {
                out_page_ids[out_idx++] = pt[static_cast<size_t>(idx)];
            }
        }

        for (int32_t i = np - keep_recent; i < np; ++i) {
            out_page_ids[out_idx++] = pt[static_cast<size_t>(i)];
        }
        return out_idx;
    }

    // Evict up to `target_pages` unreferenced LRU leaf radix-pinned pages.
    int32_t evict_lru_pages(int32_t target_pages) {
        std::lock_guard<std::mutex> lk(mu_);
        return evict_lru_locked(target_pages);
    }

    PagedPoolStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        PagedPoolStats st{};
        st.num_pages = num_pages_;
        st.page_size = PAGE_SIZE;
        st.free_pages = static_cast<int32_t>(free_list_.size());
        st.used_pages = num_pages_ - st.free_pages;
        st.pinned_pages = static_cast<int32_t>(radix_index_.size());
        st.active_seqs = static_cast<int32_t>(seqs_.size());
        st.total_forks = total_forks_;
        st.total_cow_copies = total_cow_copies_;
        st.total_evictions = total_evictions_;
        st.total_prefix_hits = total_prefix_hits_;
        return st;
    }

private:
    int32_t alloc_page_locked() {
        if (free_list_.empty()) {
            if (evict_lru_locked(1) <= 0) {
                return -1;
            }
        }
        int32_t pid = free_list_.back();
        free_list_.pop_back();
        PageSlot& slot = pages_[static_cast<size_t>(pid)];
        slot.ref_count.store(1, std::memory_order_release);
        slot.pin_count.store(0u, std::memory_order_release);
        slot.filled_tokens = 0;
        slot.radix_hash = 0ULL;
        slot.has_quest_bounds = false;
        slot.quest_head_dim = 0;
        slot.last_access = ++clock_;
        return pid;
    }

    void release_page_locked(int32_t pid) {
        if (pid < 0 || pid >= num_pages_) return;
        PageSlot& slot = pages_[static_cast<size_t>(pid)];
        int32_t prev = slot.ref_count.fetch_sub(1, std::memory_order_acq_rel);
        if (prev <= 1) {
            slot.ref_count.store(0, std::memory_order_release);
            slot.pin_count.store(0u, std::memory_order_release);
            slot.filled_tokens = 0;
            slot.radix_hash = 0ULL;
            slot.has_quest_bounds = false;
            slot.quest_head_dim = 0;
            free_list_.push_back(pid);
        }
    }

    int32_t evict_lru_locked(int32_t target_pages) {
        int32_t evicted = 0;
        while (evicted < target_pages) {
            uint64_t best_hash = 0ULL;
            uint64_t best_ts = std::numeric_limits<uint64_t>::max();
            for (const auto& kv : radix_index_) {
                const RadixPageEntry& e = kv.second;
                if (e.child_count > 0) continue;  // Only evict leaf pages
                const PageSlot& slot = pages_[static_cast<size_t>(e.page_id)];
                int32_t rc = slot.ref_count.load(std::memory_order_acquire);
                int32_t pc = static_cast<int32_t>(slot.pin_count.load(std::memory_order_acquire));
                if (rc > pc) continue;  // Still referenced by an active sequence
                if (e.last_access < best_ts) {
                    best_ts = e.last_access;
                    best_hash = kv.first;
                }
            }
            if (best_hash == 0ULL) break;

            auto vit = radix_index_.find(best_hash);
            if (vit == radix_index_.end()) break;
            int32_t pid = vit->second.page_id;
            uint64_t parent_h = vit->second.parent_hash;
            radix_index_.erase(vit);

            if (parent_h != 0ULL) {
                auto pit = radix_index_.find(parent_h);
                if (pit != radix_index_.end() && pit->second.child_count > 0) {
                    pit->second.child_count -= 1;
                }
            }

            PageSlot& slot = pages_[static_cast<size_t>(pid)];
            slot.pin_count.fetch_sub(1u, std::memory_order_acq_rel);
            slot.radix_hash = 0ULL;
            release_page_locked(pid);
            ++evicted;
            ++total_evictions_;
        }
        return evicted;
    }

    int32_t num_pages_;
    mutable std::mutex mu_;
    std::vector<PageSlot> pages_;
    std::vector<int32_t> free_list_;
    std::unordered_map<int32_t, SequenceState> seqs_;
    std::unordered_map<uint64_t, RadixPageEntry> radix_index_;
    int32_t next_seq_id_{1};
    uint64_t clock_{0};
    int64_t total_forks_{0};
    int64_t total_cow_copies_{0};
    int64_t total_evictions_{0};
    int64_t total_prefix_hits_{0};
};

}  // namespace silicon

#endif  // SILICON_LLM_PAGED_RADIX_KV_H
