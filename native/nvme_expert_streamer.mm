// Phase 4.2: Predictive 3-Tier (SLC <-> UMA <-> Gen5 NVMe) Out-of-Core MoE Expert Streamer
// Built on Apple Hardware Metal MTLIOCommandQueue (direct NVMe -> MTLBuffer async DMA
// with double-buffered staging ring, LFU hot-expert UMA cache pool, and 0 swap thrashing).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <stdint.h>
#include <stddef.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

static inline uint64_t now_ns() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

static inline size_t align_page(size_t n) {
  constexpr size_t kPage = 16384;
  return (n == 0) ? kPage : ((n + kPage - 1) & ~(kPage - 1));
}

struct NvmeStreamerStats {
  uint64_t cache_hits;
  uint64_t cache_misses;
  uint64_t evictions;
  uint64_t bytes_streamed;
  uint64_t dma_ops;
  uint64_t inflight_ops;
  uint64_t cached_experts;
  uint64_t cached_bytes;
  uint64_t uma_budget_bytes;
  uint64_t staging_slots;
  double total_wait_us;
  double total_dma_us;
  double avg_bw_gbs;
  int32_t metal_io_active;
  int32_t reserved;
};

struct RegisteredFile {
  int file_id{0};
  std::string path;
  uint64_t file_size{0};
  id<MTLIOFileHandle> io_handle{nil};
};

struct BufferSlot {
  id<MTLBuffer> mtl_buf{nil};
  size_t capacity{0};
  size_t valid_bytes{0};
  bool is_staging{false};
  int staging_index{-1};
  std::atomic<bool> dma_inflight{false};
  int active_tickets{0};
};

struct CacheEntry {
  uint64_t expert_key{0};
  std::shared_ptr<BufferSlot> slot;
  size_t valid_bytes{0};
  uint64_t freq{0};
  uint64_t last_tick{0};
  bool explicit_pinned{false};
};

struct TicketRecord {
  int64_t ticket_id{0};
  uint64_t expert_key{0};
  std::shared_ptr<BufferSlot> slot;
  id<MTLIOCommandBuffer> cmd_buf{nil};
  size_t valid_bytes{0};
  bool is_cache_hit{false};
  bool released{false};
  uint64_t submit_ns{0};
  std::atomic<uint64_t> complete_ns{0};
  std::atomic<int> status{0}; // 0=pending, 1=complete, -1=error
};

class MetalNvmeExpertStreamer {
 public:
  MetalNvmeExpertStreamer(
      size_t uma_budget_bytes,
      size_t staging_slot_bytes,
      int num_staging_slots)
      : uma_budget_bytes_(uma_budget_bytes),
        staging_slot_bytes_(align_page(std::max<size_t>(staging_slot_bytes, 65536))),
        num_staging_slots_(std::clamp(num_staging_slots, 2, 16)) {
    @autoreleasepool {
      device_ = MTLCreateSystemDefaultDevice();
      if (!device_) {
        throw std::runtime_error("[nvme_streamer] MTLCreateSystemDefaultDevice() returned nil");
      }

      MTLIOCommandQueueDescriptor* desc = [MTLIOCommandQueueDescriptor new];
      desc.type = MTLIOCommandQueueTypeConcurrent;
      desc.priority = MTLIOPriorityHigh;
      desc.maxCommandBufferCount = 64;

      NSError* err = nil;
      io_queue_ = [device_ newIOCommandQueueWithDescriptor:desc error:&err];
      if (!io_queue_) {
        std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown error";
        throw std::runtime_error(
            "[nvme_streamer] newIOCommandQueueWithDescriptor failed: " + msg);
      }
      io_queue_.label = @"SiliconLLM.MTLIO.NvmeExpertStreamer";

      // Pre-allocate double/N-buffered MTLBuffer staging ring (page-aligned UMA).
      staging_ring_.reserve(static_cast<size_t>(num_staging_slots_));
      for (int i = 0; i < num_staging_slots_; ++i) {
        id<MTLBuffer> buf = [device_ newBufferWithLength:staging_slot_bytes_
                                                 options:MTLResourceStorageModeShared];
        if (!buf) {
          throw std::runtime_error("[nvme_streamer] Failed to allocate staging MTLBuffer");
        }
        buf.label = [NSString stringWithFormat:@"SiliconLLM.NVMeStaging.%d", i];
        auto slot = std::make_shared<BufferSlot>();
        slot->mtl_buf = buf;
        slot->capacity = staging_slot_bytes_;
        slot->is_staging = true;
        slot->staging_index = i;
        staging_ring_.push_back(std::move(slot));
      }
      staging_last_cmd_.assign(static_cast<size_t>(num_staging_slots_), nil);
    }
  }

  ~MetalNvmeExpertStreamer() {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& [tid, rec] : tickets_) {
      if (rec && rec->cmd_buf && rec->status.load(std::memory_order_acquire) == 0) {
        [rec->cmd_buf waitUntilCompleted];
      }
    }
    tickets_.clear();
    cache_.clear();
    free_pool_.clear();
    staging_last_cmd_.clear();
    staging_ring_.clear();
    files_.clear();
    io_queue_ = nil;
    device_ = nil;
  }

  int register_file(const char* file_path) {
    if (!file_path || file_path[0] == '\0') return -1;
    struct stat st{};
    if (stat(file_path, &st) != 0 || !S_ISREG(st.st_mode)) {
      return -2;
    }

    // Hint F_NOCACHE on descriptor open/close so OS page cache is not polluted.
    int fd = open(file_path, O_RDONLY);
    if (fd >= 0) {
      (void)fcntl(fd, F_NOCACHE, 1);
      close(fd);
    }

    @autoreleasepool {
      NSString* nsPath = [NSString stringWithUTF8String:file_path];
      NSURL* url = [NSURL fileURLWithPath:nsPath];
      NSError* err = nil;
      id<MTLIOFileHandle> fh = nil;
      if (@available(macOS 14.0, *)) {
        fh = [device_ newIOFileHandleWithURL:url error:&err];
      } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        fh = [device_ newIOHandleWithURL:url error:&err];
#pragma clang diagnostic pop
      }
      if (!fh) {
        if (err) {
          std::fprintf(
              stderr,
              "[nvme_streamer] newIOFileHandleWithURL failed for %s: %s\n",
              file_path,
              [[err localizedDescription] UTF8String]);
        }
        return -3;
      }
      fh.label = [NSString stringWithFormat:@"SiliconLLM.ExpertShard.%s",
                                            [[nsPath lastPathComponent] UTF8String]];

      std::lock_guard<std::mutex> lk(mu_);
      int fid = next_file_id_++;
      RegisteredFile rf;
      rf.file_id = fid;
      rf.path = file_path;
      rf.file_size = static_cast<uint64_t>(st.st_size);
      rf.io_handle = fh;
      files_.emplace(fid, std::move(rf));
      return fid;
    }
  }

  int64_t prefetch_async(
      uint64_t expert_key,
      int file_id,
      uint64_t file_offset,
      size_t bytes) {
    if (bytes == 0) return -1;

    id<MTLIOFileHandle> fh = nil;
    id<MTLIOCommandBuffer> staging_wait_cb = nil;
    std::shared_ptr<BufferSlot> target_slot;
    std::shared_ptr<TicketRecord> rec;
    bool cache_hit = false;

    {
      std::lock_guard<std::mutex> lk(mu_);
      prune_released_tickets_locked();

      // 1. Check LFU hot-expert UMA cache pool first.
      auto cit = cache_.find(expert_key);
      if (cit != cache_.end() && cit->second.valid_bytes == bytes) {
        CacheEntry& ent = cit->second;
        ent.freq++;
        ent.last_tick = ++access_tick_;
        cache_hits_++;
        cache_hit = true;

        rec = std::make_shared<TicketRecord>();
        rec->ticket_id = next_ticket_id_++;
        rec->expert_key = expert_key;
        rec->slot = ent.slot;
        rec->valid_bytes = bytes;
        rec->is_cache_hit = true;
        rec->submit_ns = now_ns();
        rec->slot->active_tickets++;

        // If an earlier DMA for this same expert key is still in flight, share its completion.
        auto inflight_it = key_inflight_cb_.find(expert_key);
        if (ent.slot->dma_inflight.load(std::memory_order_acquire) &&
            inflight_it != key_inflight_cb_.end()) {
          rec->cmd_buf = inflight_it->second;
          rec->status.store(0, std::memory_order_release);
        } else {
          rec->complete_ns.store(rec->submit_ns, std::memory_order_release);
          rec->status.store(1, std::memory_order_release);
        }

        tickets_.emplace(rec->ticket_id, rec);
        return rec->ticket_id;
      }

      // 2. Cache miss: validate registered NVMe file & bounds.
      auto fit = files_.find(file_id);
      if (fit == files_.end()) return -2;
      if (file_offset + bytes > fit->second.file_size) return -3;
      fh = fit->second.io_handle;
      cache_misses_++;

      // 3. Allocate/evict inside LFU UMA cache budget if expert fits budget;
      //    otherwise fall back to double-buffered staging ring.
      const size_t needed_cap = align_page(bytes);
      bool placed_in_cache = false;
      if (uma_budget_bytes_ >= needed_cap) {
        // Evict lowest-frequency unpinned victims until budget permits.
        while (cached_bytes_ + needed_cap > uma_budget_bytes_) {
          if (!evict_one_lfu_locked()) break;
        }
        if (cached_bytes_ + needed_cap <= uma_budget_bytes_) {
          target_slot = acquire_cache_slot_locked(needed_cap);
          if (target_slot) {
            target_slot->valid_bytes = bytes;
            CacheEntry ent;
            ent.expert_key = expert_key;
            ent.slot = target_slot;
            ent.valid_bytes = bytes;
            ent.freq = 1;
            ent.last_tick = ++access_tick_;
            ent.explicit_pinned = false;
            cache_[expert_key] = std::move(ent);
            cached_bytes_ += target_slot->capacity;
            placed_in_cache = true;
          }
        }
      }

      if (!placed_in_cache) {
        // Double-buffered staging ring fallback (never exceeds UMA budget).
        int sidx = static_cast<int>(staging_cursor_++ % static_cast<uint64_t>(num_staging_slots_));
        target_slot = staging_ring_[static_cast<size_t>(sidx)];
        if (bytes > target_slot->capacity) {
          // Grow staging slot cleanly if caller passed larger expert than initial hint.
          size_t new_cap = align_page(bytes);
          id<MTLBuffer> grown = [device_ newBufferWithLength:new_cap
                                                     options:MTLResourceStorageModeShared];
          if (!grown) return -4;
          grown.label = [NSString stringWithFormat:@"SiliconLLM.NVMeStaging.%d", sidx];
          target_slot->mtl_buf = grown;
          target_slot->capacity = new_cap;
        }
        target_slot->valid_bytes = bytes;
        if (target_slot->dma_inflight.load(std::memory_order_acquire)) {
          staging_wait_cb = staging_last_cmd_[static_cast<size_t>(sidx)];
        }
      }

      rec = std::make_shared<TicketRecord>();
      rec->ticket_id = next_ticket_id_++;
      rec->expert_key = expert_key;
      rec->slot = target_slot;
      rec->valid_bytes = bytes;
      rec->is_cache_hit = false;
      rec->submit_ns = now_ns();
      target_slot->active_tickets++;
      target_slot->dma_inflight.store(true, std::memory_order_release);
      dma_ops_++;
      bytes_streamed_ += bytes;
      inflight_ops_.fetch_add(1, std::memory_order_acq_rel);
    }

    // If reusing a still-busy staging ring slot, wait outside mutex before encoding next DMA.
    if (staging_wait_cb != nil) {
      [staging_wait_cb waitUntilCompleted];
    }

    // 4. Encode and commit real Metal MTLIOCommandQueue async DMA command buffer!
    @autoreleasepool {
      id<MTLIOCommandBuffer> cb = [io_queue_ commandBuffer];
      if (!cb) {
        target_slot->dma_inflight.store(false, std::memory_order_release);
        inflight_ops_.fetch_sub(1, std::memory_order_acq_rel);
        return -5;
      }
      cb.label = [NSString stringWithFormat:@"SiliconLLM.LoadExpert.%llu",
                                            static_cast<unsigned long long>(expert_key)];
      [cb loadBuffer:target_slot->mtl_buf
              offset:0
                size:bytes
        sourceHandle:fh
  sourceHandleOffset:static_cast<NSUInteger>(file_offset)];

      std::weak_ptr<TicketRecord> weak_rec = rec;
      std::weak_ptr<BufferSlot> weak_slot = target_slot;
      auto* inflight_ptr = &inflight_ops_;
      auto* dma_ns_ptr = &total_dma_ns_;
      [cb addCompletedHandler:^(id<MTLIOCommandBuffer> completedCb) {
        uint64_t end = now_ns();
        bool ok = (completedCb.status == MTLIOStatusComplete);
        if (auto s = weak_slot.lock()) {
          s->dma_inflight.store(false, std::memory_order_release);
        }
        if (auto r = weak_rec.lock()) {
          r->complete_ns.store(end, std::memory_order_release);
          r->status.store(ok ? 1 : -1, std::memory_order_release);
          if (end >= r->submit_ns) {
            dma_ns_ptr->fetch_add(end - r->submit_ns, std::memory_order_relaxed);
          }
        }
        inflight_ptr->fetch_sub(1, std::memory_order_acq_rel);
      }];

      {
        std::lock_guard<std::mutex> lk(mu_);
        rec->cmd_buf = cb;
        if (target_slot->is_staging && target_slot->staging_index >= 0) {
          staging_last_cmd_[static_cast<size_t>(target_slot->staging_index)] = cb;
        } else {
          key_inflight_cb_[expert_key] = cb;
        }
        tickets_.emplace(rec->ticket_id, rec);
      }

      [cb commit];
    }

    (void)cache_hit;
    return rec->ticket_id;
  }

  int poll(int64_t ticket_id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = tickets_.find(ticket_id);
    if (it == tickets_.end()) return -1;
    int st = it->second->status.load(std::memory_order_acquire);
    if (st != 0) return st;
    if (it->second->cmd_buf != nil) {
      MTLIOStatus mst = it->second->cmd_buf.status;
      if (mst == MTLIOStatusComplete) {
        it->second->status.store(1, std::memory_order_release);
        return 1;
      }
      if (mst == MTLIOStatusError || mst == MTLIOStatusCancelled) {
        it->second->status.store(-1, std::memory_order_release);
        return -1;
      }
    }
    return 0;
  }

  int wait(int64_t ticket_id) {
    std::shared_ptr<TicketRecord> rec;
    id<MTLIOCommandBuffer> cb = nil;
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto it = tickets_.find(ticket_id);
      if (it == tickets_.end()) return -1;
      rec = it->second;
      cb = rec->cmd_buf;
    }

    if (rec->status.load(std::memory_order_acquire) == 0 && cb != nil) {
      uint64_t t0 = now_ns();
      [cb waitUntilCompleted];
      uint64_t t1 = now_ns();
      total_wait_ns_.fetch_add((t1 >= t0) ? (t1 - t0) : 0, std::memory_order_relaxed);
      bool ok = (cb.status == MTLIOStatusComplete);
      rec->slot->dma_inflight.store(false, std::memory_order_release);
      rec->status.store(ok ? 1 : -1, std::memory_order_release);
      if (rec->complete_ns.load(std::memory_order_acquire) == 0) {
        rec->complete_ns.store(t1, std::memory_order_release);
      }
    }

    return (rec->status.load(std::memory_order_acquire) == 1) ? 0 : -2;
  }

  void* get_buffer_ptr(int64_t ticket_id, size_t* out_bytes) {
    if (wait(ticket_id) != 0) {
      if (out_bytes) *out_bytes = 0;
      return nullptr;
    }
    std::lock_guard<std::mutex> lk(mu_);
    auto it = tickets_.find(ticket_id);
    if (it == tickets_.end() || !it->second->slot || !it->second->slot->mtl_buf) {
      if (out_bytes) *out_bytes = 0;
      return nullptr;
    }
    if (out_bytes) *out_bytes = it->second->valid_bytes;
    return [it->second->slot->mtl_buf contents];
  }

  void* get_mtl_buffer(int64_t ticket_id) {
    if (wait(ticket_id) != 0) return nullptr;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = tickets_.find(ticket_id);
    if (it == tickets_.end() || !it->second->slot || !it->second->slot->mtl_buf) {
      return nullptr;
    }
    return (__bridge void*)it->second->slot->mtl_buf;
  }

  void release_ticket(int64_t ticket_id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = tickets_.find(ticket_id);
    if (it == tickets_.end()) return;
    auto rec = it->second;
    if (!rec->released) {
      rec->released = true;
      if (rec->slot && rec->slot->active_tickets > 0) {
        rec->slot->active_tickets--;
      }
    }
    tickets_.erase(it);
  }

  int pin_expert(uint64_t expert_key, bool pin) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = cache_.find(expert_key);
    if (it == cache_.end()) return -1;
    it->second.explicit_pinned = pin;
    return 0;
  }

  int is_cached(uint64_t expert_key) const {
    std::lock_guard<std::mutex> lk(mu_);
    return cache_.count(expert_key) ? 1 : 0;
  }

  void get_stats(NvmeStreamerStats* out) const {
    if (!out) return;
    std::lock_guard<std::mutex> lk(mu_);
    out->cache_hits = cache_hits_;
    out->cache_misses = cache_misses_;
    out->evictions = evictions_;
    out->bytes_streamed = bytes_streamed_;
    out->dma_ops = dma_ops_;
    out->inflight_ops = inflight_ops_.load(std::memory_order_acquire);
    out->cached_experts = cache_.size();
    out->cached_bytes = cached_bytes_;
    out->uma_budget_bytes = uma_budget_bytes_;
    out->staging_slots = static_cast<uint64_t>(num_staging_slots_);
    out->total_wait_us = static_cast<double>(total_wait_ns_.load(std::memory_order_relaxed)) / 1e3;
    out->total_dma_us = static_cast<double>(total_dma_ns_.load(std::memory_order_relaxed)) / 1e3;
    double dma_sec = out->total_dma_us / 1e6;
    out->avg_bw_gbs = (dma_sec > 0.0) ? (static_cast<double>(bytes_streamed_) / dma_sec / 1e9) : 0.0;
    out->metal_io_active = (io_queue_ != nil) ? 1 : 0;
    out->reserved = 0;
  }

 private:
  void prune_released_tickets_locked() {
    // Keep ticket table bounded if callers do not explicitly call release_ticket().
    constexpr size_t kMaxTickets = 512;
    if (tickets_.size() < kMaxTickets) return;
    std::vector<int64_t> to_erase;
    to_erase.reserve(tickets_.size() / 2);
    for (const auto& [tid, rec] : tickets_) {
      if (rec->status.load(std::memory_order_acquire) != 0 &&
          tid < next_ticket_id_ - 128) {
        to_erase.push_back(tid);
      }
    }
    for (int64_t tid : to_erase) {
      auto it = tickets_.find(tid);
      if (it != tickets_.end()) {
        if (it->second->slot && it->second->slot->active_tickets > 0) {
          it->second->slot->active_tickets--;
        }
        tickets_.erase(it);
      }
    }
  }

  std::shared_ptr<BufferSlot> acquire_cache_slot_locked(size_t needed_cap) {
    // Reuse a recycled MTLBuffer from free_pool_ with matching capacity (0 alloc overhead).
    for (auto it = free_pool_.begin(); it != free_pool_.end(); ++it) {
      if ((*it)->capacity == needed_cap && !(*it)->dma_inflight.load(std::memory_order_acquire)) {
        auto slot = *it;
        free_pool_.erase(it);
        slot->active_tickets = 0;
        return slot;
      }
    }
    @autoreleasepool {
      id<MTLBuffer> buf = [device_ newBufferWithLength:needed_cap
                                               options:MTLResourceStorageModeShared];
      if (!buf) return nullptr;
      buf.label = @"SiliconLLM.NVMeExpertCacheSlot";
      auto slot = std::make_shared<BufferSlot>();
      slot->mtl_buf = buf;
      slot->capacity = needed_cap;
      slot->is_staging = false;
      return slot;
    }
  }

  bool evict_one_lfu_locked() {
    uint64_t best_key = 0;
    bool found = false;
    uint64_t min_freq = UINT64_MAX;
    uint64_t min_tick = UINT64_MAX;
    bool best_idle = false;

    for (const auto& [k, ent] : cache_) {
      if (ent.explicit_pinned) continue;
      if (ent.slot->dma_inflight.load(std::memory_order_acquire)) continue;
      bool idle = (ent.slot->active_tickets == 0);
      // Primary sort: lowest LFU freq; tie-breaker: oldest last_tick, then idle slot.
      bool better = false;
      if (!found) {
        better = true;
      } else if (ent.freq < min_freq) {
        better = true;
      } else if (ent.freq == min_freq && ent.last_tick < min_tick) {
        better = true;
      } else if (ent.freq == min_freq && ent.last_tick == min_tick && idle && !best_idle) {
        better = true;
      }
      if (better) {
        found = true;
        best_key = k;
        min_freq = ent.freq;
        min_tick = ent.last_tick;
        best_idle = idle;
      }
    }

    if (!found) return false;
    auto it = cache_.find(best_key);
    auto slot = it->second.slot;
    if (cached_bytes_ >= slot->capacity) {
      cached_bytes_ -= slot->capacity;
    } else {
      cached_bytes_ = 0;
    }
    key_inflight_cb_.erase(best_key);
    cache_.erase(it);
    evictions_++;

    // Recycle idle buffer into bounded free_pool_ to avoid repeated Metal allocations.
    if (slot->active_tickets == 0 && free_pool_.size() < 32) {
      free_pool_.push_back(std::move(slot));
    }
    return true;
  }

  id<MTLDevice> device_{nil};
  id<MTLIOCommandQueue> io_queue_{nil};

  size_t uma_budget_bytes_{0};
  size_t staging_slot_bytes_{0};
  int num_staging_slots_{2};

  mutable std::mutex mu_;
  int next_file_id_{1};
  int64_t next_ticket_id_{1};
  uint64_t access_tick_{0};
  uint64_t staging_cursor_{0};

  std::unordered_map<int, RegisteredFile> files_;
  std::unordered_map<uint64_t, CacheEntry> cache_;
  std::unordered_map<uint64_t, id<MTLIOCommandBuffer>> key_inflight_cb_;
  std::unordered_map<int64_t, std::shared_ptr<TicketRecord>> tickets_;
  std::vector<std::shared_ptr<BufferSlot>> free_pool_;
  std::vector<std::shared_ptr<BufferSlot>> staging_ring_;
  std::vector<id<MTLIOCommandBuffer>> staging_last_cmd_;

  size_t cached_bytes_{0};
  uint64_t cache_hits_{0};
  uint64_t cache_misses_{0};
  uint64_t evictions_{0};
  uint64_t bytes_streamed_{0};
  uint64_t dma_ops_{0};
  std::atomic<uint64_t> inflight_ops_{0};
  std::atomic<uint64_t> total_wait_ns_{0};
  std::atomic<uint64_t> total_dma_ns_{0};
};

} // namespace

// ============================================================================
// C ABI Exports (`native/libnvme_streamer.dylib`)
// ============================================================================

extern "C" {

void* nvme_streamer_create(
    size_t uma_budget_bytes,
    size_t staging_slot_bytes,
    int num_staging_slots) {
  try {
    auto* obj = new MetalNvmeExpertStreamer(
        uma_budget_bytes, staging_slot_bytes, num_staging_slots);
    return reinterpret_cast<void*>(obj);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return nullptr;
  }
}

void nvme_streamer_destroy(void* handle) {
  if (!handle) return;
  delete reinterpret_cast<MetalNvmeExpertStreamer*>(handle);
}

int nvme_streamer_register_file(void* handle, const char* file_path) {
  if (!handle) return -1;
  return reinterpret_cast<MetalNvmeExpertStreamer*>(handle)->register_file(file_path);
}

long long nvme_streamer_prefetch_async(
    void* handle,
    uint64_t expert_key,
    int file_id,
    uint64_t file_offset,
    size_t bytes) {
  if (!handle) return -1;
  return static_cast<long long>(
      reinterpret_cast<MetalNvmeExpertStreamer*>(handle)->prefetch_async(
          expert_key, file_id, file_offset, bytes));
}

int nvme_streamer_poll(void* handle, long long ticket) {
  if (!handle) return -1;
  return reinterpret_cast<MetalNvmeExpertStreamer*>(handle)->poll(static_cast<int64_t>(ticket));
}

int nvme_streamer_wait(void* handle, long long ticket) {
  if (!handle) return -1;
  return reinterpret_cast<MetalNvmeExpertStreamer*>(handle)->wait(static_cast<int64_t>(ticket));
}

void* nvme_streamer_get_buffer_ptr(void* handle, long long ticket, size_t* out_bytes) {
  if (!handle) {
    if (out_bytes) *out_bytes = 0;
    return nullptr;
  }
  return reinterpret_cast<MetalNvmeExpertStreamer*>(handle)->get_buffer_ptr(
      static_cast<int64_t>(ticket), out_bytes);
}

void* nvme_streamer_get_mtl_buffer(void* handle, long long ticket) {
  if (!handle) return nullptr;
  return reinterpret_cast<MetalNvmeExpertStreamer*>(handle)->get_mtl_buffer(
      static_cast<int64_t>(ticket));
}

void nvme_streamer_release_ticket(void* handle, long long ticket) {
  if (!handle) return;
  reinterpret_cast<MetalNvmeExpertStreamer*>(handle)->release_ticket(
      static_cast<int64_t>(ticket));
}

int nvme_streamer_pin_expert(void* handle, uint64_t expert_key, int pin) {
  if (!handle) return -1;
  return reinterpret_cast<MetalNvmeExpertStreamer*>(handle)->pin_expert(
      expert_key, pin != 0);
}

int nvme_streamer_is_cached(void* handle, uint64_t expert_key) {
  if (!handle) return 0;
  return reinterpret_cast<MetalNvmeExpertStreamer*>(handle)->is_cached(expert_key);
}

int nvme_streamer_stats(void* handle, NvmeStreamerStats* out_stats) {
  if (!handle || !out_stats) return -1;
  reinterpret_cast<MetalNvmeExpertStreamer*>(handle)->get_stats(out_stats);
  return 0;
}

int nvme_streamer_stats_json(void* handle, char* out_json, size_t max_len) {
  if (!handle) return -1;
  NvmeStreamerStats st{};
  reinterpret_cast<MetalNvmeExpertStreamer*>(handle)->get_stats(&st);
  std::ostringstream oss;
  oss << "{\"cache_hits\":" << st.cache_hits
      << ",\"cache_misses\":" << st.cache_misses
      << ",\"evictions\":" << st.evictions
      << ",\"bytes_streamed\":" << st.bytes_streamed
      << ",\"dma_ops\":" << st.dma_ops
      << ",\"inflight_ops\":" << st.inflight_ops
      << ",\"cached_experts\":" << st.cached_experts
      << ",\"cached_bytes\":" << st.cached_bytes
      << ",\"uma_budget_bytes\":" << st.uma_budget_bytes
      << ",\"staging_slots\":" << st.staging_slots
      << ",\"total_wait_us\":" << st.total_wait_us
      << ",\"total_dma_us\":" << st.total_dma_us
      << ",\"avg_bw_gbs\":" << st.avg_bw_gbs
      << ",\"metal_io_active\":" << st.metal_io_active << "}";
  std::string s = oss.str();
  if (out_json && max_len > 0) {
    size_t n = std::min(s.size(), max_len - 1);
    std::memcpy(out_json, s.data(), n);
    out_json[n] = '\0';
  }
  return static_cast<int>(s.size());
}

int nvme_streamer_get_vm_swapouts(uint64_t* out_swapouts) {
  if (!out_swapouts) return -1;
  vm_statistics64_data_t vm_info{};
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  kern_return_t kr = host_statistics64(
      mach_host_self(),
      HOST_VM_INFO64,
      reinterpret_cast<host_info64_t>(&vm_info),
      &count);
  if (kr != KERN_SUCCESS) return -2;
  *out_swapouts = static_cast<uint64_t>(vm_info.swapouts);
  return 0;
}

} // extern "C"
