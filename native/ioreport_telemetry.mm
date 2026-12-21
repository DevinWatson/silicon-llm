// Zero-sudo Apple Silicon (M1..M5) Hardware Power, GPU Residency, DVFS Clock,
// Mach rusage_info_v6, IOAccelerator PerformanceStatistics & 20ms Time-Series Monitor.
// Uses macOS libIOReport.dylib ("Energy Model" + "GPU Stats" + "CPU Stats"),
// IOKit IOAccelerator / pmgr, <libproc.h> proc_pid_rusage, and <mach/mach.h> task_vm_info.

#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#include <libproc.h>
#include <mach/mach.h>
#include <sys/resource.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

extern "C" {
typedef struct __IOReportSubscription* IOReportSubscriptionRef;

CFDictionaryRef IOReportCopyChannelsInGroup(CFStringRef group, CFStringRef subgroup, uint64_t a, uint64_t b, uint64_t c);
void IOReportMergeChannels(CFMutableDictionaryRef a, CFDictionaryRef b, CFTypeRef null_arg);
IOReportSubscriptionRef IOReportCreateSubscription(
    void* a,
    CFMutableDictionaryRef desiredChannels,
    CFMutableDictionaryRef* subbedChannels,
    uint64_t channel_id,
    CFTypeRef b
);
CFDictionaryRef IOReportCreateSamples(IOReportSubscriptionRef sub, CFMutableDictionaryRef subbedChannels, CFTypeRef a);
CFDictionaryRef IOReportCreateSamplesDelta(CFDictionaryRef prev, CFDictionaryRef curr, CFTypeRef a);
int IOReportIterate(CFDictionaryRef samples, int (^block)(CFDictionaryRef sample));

int32_t IOReportChannelGetFormat(CFDictionaryRef sample);
CFStringRef IOReportChannelGetGroup(CFDictionaryRef sample);
CFStringRef IOReportChannelGetSubGroup(CFDictionaryRef sample);
CFStringRef IOReportChannelGetChannelName(CFDictionaryRef sample);
CFStringRef IOReportChannelGetUnitLabel(CFDictionaryRef sample);
int64_t IOReportSimpleGetIntegerValue(CFDictionaryRef sample, int32_t idx);

int32_t IOReportStateGetCount(CFDictionaryRef sample);
CFStringRef IOReportStateGetNameForIndex(CFDictionaryRef sample, int32_t idx);
int64_t IOReportStateGetResidency(CFDictionaryRef sample, int32_t idx);
}

namespace {

enum {
    kIOReportFormatSimple = 1,
    kIOReportFormatState  = 2,
};

std::string cfstr_to_std(CFStringRef s) {
    if (!s) return "";
    const char* c = CFStringGetCStringPtr(s, kCFStringEncodingUTF8);
    if (c) return std::string(c);
    char buf[256];
    if (CFStringGetCString(s, buf, sizeof(buf), kCFStringEncodingUTF8)) {
        return std::string(buf);
    }
    return "";
}

double scale_to_joules(int64_t raw_val, const std::string& unit) {
    std::string u;
    for (char ch : unit) {
        if (ch != ' ' && ch != '\t') u.push_back(ch);
    }
    if (u == "nJ") return double(raw_val) * 1e-9;
    if (u == "uJ") return double(raw_val) * 1e-6;
    if (u == "mJ") return double(raw_val) * 1e-3;
    if (u == "J")  return double(raw_val);
    return double(raw_val) * 1e-3;
}

std::vector<double> read_gpu_dvfs_freqs_mhz() {
    std::vector<double> freqs_mhz;
    CFMutableDictionaryRef match = IOServiceMatching("AppleARMIODevice");
    if (!match) return freqs_mhz;

    io_iterator_t iter = 0;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, match, &iter) != KERN_SUCCESS) {
        return freqs_mhz;
    }

    io_registry_entry_t entry = 0;
    while ((entry = IOIteratorNext(iter)) != 0) {
        io_name_t name;
        if (IORegistryEntryGetName(entry, name) == KERN_SUCCESS && std::strcmp(name, "pmgr") == 0) {
            const CFStringRef keys[2] = {CFSTR("voltage-states9"), CFSTR("voltage-states8")};
            for (int ki = 0; ki < 2 && freqs_mhz.empty(); ++ki) {
                CFTypeRef prop = IORegistryEntryCreateCFProperty(entry, keys[ki], kCFAllocatorDefault, 0);
                if (prop && CFGetTypeID(prop) == CFDataGetTypeID()) {
                    CFDataRef data = (CFDataRef)prop;
                    CFIndex len = CFDataGetLength(data);
                    const uint8_t* ptr = CFDataGetBytePtr(data);
                    for (CFIndex off = 0; off + 8 <= len; off += 8) {
                        uint32_t raw_f = 0;
                        std::memcpy(&raw_f, ptr + off, sizeof(uint32_t));
                        if (raw_f > 0) {
                            double mhz = (raw_f > 10000000u) ? (double(raw_f) / 1e6) : (double(raw_f) / 1e3);
                            if (mhz >= 100.0 && mhz <= 5000.0) {
                                freqs_mhz.push_back(mhz);
                            }
                        }
                    }
                }
                if (prop) CFRelease(prop);
            }
        }
        IOObjectRelease(entry);
    }
    IOObjectRelease(iter);
    return freqs_mhz;
}

struct IOAccelSnapshot {
    int device_util_pct = 0;
    int renderer_util_pct = 0;
    int tiler_util_pct = 0;
    int64_t alloc_sys_mem = 0;
    int64_t in_use_sys_mem = 0;
    int64_t driver_sys_mem = 0;
    int64_t pb_size = 0;
    int64_t tiled_scene_bytes = 0;
    int64_t recovery_count = 0;
};

IOAccelSnapshot read_ioaccelerator_stats() {
    IOAccelSnapshot out;
    io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("IOAccelerator"));
    if (!svc) return out;

    CFMutableDictionaryRef props = nullptr;
    if (IORegistryEntryCreateCFProperties(svc, &props, kCFAllocatorDefault, 0) == KERN_SUCCESS && props) {
        NSDictionary* ns = (__bridge NSDictionary*)props;
        NSDictionary* perf = ns[@"PerformanceStatistics"];
        if ([perf isKindOfClass:[NSDictionary class]]) {
            auto get_int = [&](NSString* key) -> int {
                NSNumber* n = perf[key];
                return n ? [n intValue] : 0;
            };
            auto get_i64 = [&](NSString* key) -> int64_t {
                NSNumber* n = perf[key];
                return n ? [n longLongValue] : 0;
            };
            out.device_util_pct = get_int(@"Device Utilization %");
            out.renderer_util_pct = get_int(@"Renderer Utilization %");
            out.tiler_util_pct = get_int(@"Tiler Utilization %");
            out.alloc_sys_mem = get_i64(@"Alloc system memory");
            out.in_use_sys_mem = get_i64(@"In use system memory");
            out.driver_sys_mem = get_i64(@"In use system memory (driver)");
            out.pb_size = get_i64(@"Allocated PB Size");
            out.tiled_scene_bytes = get_i64(@"TiledSceneBytes");
            out.recovery_count = get_i64(@"recoveryCount");
        }
        CFRelease(props);
    }
    IOObjectRelease(svc);
    return out;
}

bool read_rusage_v6(int pid, rusage_info_v6* out) {
    if (pid <= 0 || !out) return false;
    std::memset(out, 0, sizeof(*out));
    return proc_pid_rusage(pid, RUSAGE_INFO_V6, reinterpret_cast<rusage_info_t*>(out)) == 0;
}

struct TaskVMSnapshot {
    bool valid = false;
    uint64_t compressed = 0;
    uint64_t internal = 0;
    uint64_t external = 0;
    uint64_t reusable = 0;
    uint64_t resident = 0;
    uint64_t phys_footprint = 0;
    uint64_t ledger_graphics = 0;
};

TaskVMSnapshot read_self_task_vm_info() {
    TaskVMSnapshot out;
    task_vm_info_data_t vm_info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm_info), &count) == KERN_SUCCESS) {
        out.valid = true;
        out.compressed = vm_info.compressed;
        out.internal = vm_info.internal;
        out.external = vm_info.external;
        out.reusable = vm_info.reusable;
        out.resident = vm_info.resident_size;
        out.phys_footprint = vm_info.phys_footprint;
#if defined(TASK_VM_INFO_REV5_COUNT)
        out.ledger_graphics = vm_info.ledger_tag_graphics_footprint;
#endif
    }
    return out;
}

struct TimeSeriesSample {
    double t_ms = 0.0;
    double gpu_w = 0.0;
    double ane_w = 0.0;
    double cpu_w = 0.0;
    double dram_w = 0.0;
    double gpu_mhz = 0.0;
    double gpu_act_pct = 0.0;
    double ioaccel_in_use_mib = 0.0;
};

struct ClusterTicks {
    double active = 0.0;
    double total = 0.0;
};

static constexpr size_t kMaxTimeSeriesSamples = 2000;

struct TelemetryContext {
    IOReportSubscriptionRef sub = nullptr;
    CFMutableDictionaryRef subbed_channels = nullptr;
    CFDictionaryRef prev_sample = nullptr;
    std::chrono::steady_clock::time_point start_tp;
    std::chrono::steady_clock::time_point last_step_tp;
    std::vector<double> gpu_freqs_mhz;

    int target_pid = 0;
    bool rusage_start_ok = false;
    rusage_info_v6 rusage_start{};
    IOAccelSnapshot ioaccel_start{};

    std::atomic<bool> running{false};
    std::thread poller;
    std::mutex mu;

    double cpu_j = 0.0;
    double gpu_j = 0.0;
    double gpu_sram_j = 0.0;
    double ane_j = 0.0;
    double dram_j = 0.0;

    double gpu_active_ticks = 0.0;
    double gpu_total_ticks = 0.0;
    double gpu_weighted_mhz = 0.0;

    double cltm_throttled_ticks = 0.0;
    double cltm_total_ticks = 0.0;
    double afr_active_ticks = 0.0;
    double afr_total_ticks = 0.0;

    int64_t gpu_cdm_submissions = 0;
    std::unordered_map<std::string, int64_t> gpu_throttle_events;
    std::unordered_map<std::string, int64_t> gpu_ctx_switch_buckets;
    std::unordered_map<std::string, ClusterTicks> cpu_clusters;

    std::unordered_map<std::string, double> rail_joules;
    std::unordered_map<std::string, int64_t> pstate_ticks;
    std::vector<TimeSeriesSample> timeseries;

    void reset_accumulators() {
        cpu_j = gpu_j = gpu_sram_j = ane_j = dram_j = 0.0;
        gpu_active_ticks = gpu_total_ticks = gpu_weighted_mhz = 0.0;
        cltm_throttled_ticks = cltm_total_ticks = 0.0;
        afr_active_ticks = afr_total_ticks = 0.0;
        gpu_cdm_submissions = 0;
        gpu_throttle_events.clear();
        gpu_ctx_switch_buckets.clear();
        cpu_clusters.clear();
        rail_joules.clear();
        pstate_ticks.clear();
        timeseries.clear();
    }

    void accumulate_step() {
        @autoreleasepool {
            std::lock_guard<std::mutex> lk(mu);
            if (!prev_sample) return;
            auto now_tp = std::chrono::steady_clock::now();
            double dt_slice = std::chrono::duration<double>(now_tp - last_step_tp).count();
            if (dt_slice < 1e-6) dt_slice = 1e-6;
            last_step_tp = now_tp;

            CFDictionaryRef curr = IOReportCreateSamples(sub, subbed_channels, nullptr);
            if (!curr) return;
            CFDictionaryRef delta = IOReportCreateSamplesDelta(prev_sample, curr, nullptr);
            CFRelease(prev_sample);
            prev_sample = curr;
            if (!delta) return;

            __block double s_cpu_j = 0.0;
            __block double s_gpu_j = 0.0;
            __block double s_gpu_sram_j = 0.0;
            __block double s_ane_j = 0.0;
            __block double s_dram_j = 0.0;
            __block double s_gpu_act = 0.0;
            __block double s_gpu_tot = 0.0;
            __block double s_gpu_wmhz = 0.0;

            IOReportIterate(delta, ^int(CFDictionaryRef item) {
                std::string grp = cfstr_to_std(IOReportChannelGetGroup(item));
                std::string subgrp = cfstr_to_std(IOReportChannelGetSubGroup(item));
                std::string ch  = cfstr_to_std(IOReportChannelGetChannelName(item));
                std::string unit = cfstr_to_std(IOReportChannelGetUnitLabel(item));
                int32_t fmt = IOReportChannelGetFormat(item);

                if (grp == "Energy Model" && fmt == kIOReportFormatSimple) {
                    int64_t raw = IOReportSimpleGetIntegerValue(item, 0);
                    if (raw < 0 && (raw + (1LL << 32)) > 0) {
                        raw += (1LL << 32);
                    }
                    double j = scale_to_joules(raw, unit);
                    if (j > 0.0) {
                        rail_joules[ch] += j;
                        if (ch == "CPU Energy") {
                            cpu_j += j;
                            s_cpu_j += j;
                        } else if (ch == "GPU Energy") {
                            gpu_j += j;
                            s_gpu_j += j;
                        } else if (ch == "GPU SRAM" || ch == "GPU SRAM0" || ch == "GPU SRAM1") {
                            gpu_sram_j += j;
                            s_gpu_sram_j += j;
                        } else if (ch.rfind("ANE", 0) == 0) {
                            ane_j += j;
                            s_ane_j += j;
                        } else if (ch.rfind("DRAM", 0) == 0 || ch.rfind("DCS", 0) == 0) {
                            dram_j += j;
                            s_dram_j += j;
                        }
                    }
                } else if (grp == "GPU Stats") {
                    if (fmt == kIOReportFormatState && ch == "GPUPH") {
                        int32_t n_states = IOReportStateGetCount(item);
                        int active_p_idx = 0;
                        for (int32_t i = 0; i < n_states; ++i) {
                            std::string sname = cfstr_to_std(IOReportStateGetNameForIndex(item, i));
                            int64_t res = IOReportStateGetResidency(item, i);
                            if (res > 0) {
                                pstate_ticks[sname] += res;
                                gpu_total_ticks += double(res);
                                s_gpu_tot += double(res);
                            }
                            if (sname != "OFF" && sname != "IDLE" && sname != "DOWN") {
                                if (res > 0) {
                                    gpu_active_ticks += double(res);
                                    s_gpu_act += double(res);
                                    if (active_p_idx < int(gpu_freqs_mhz.size())) {
                                        double w = double(res) * gpu_freqs_mhz[active_p_idx];
                                        gpu_weighted_mhz += w;
                                        s_gpu_wmhz += w;
                                    }
                                }
                                active_p_idx++;
                            }
                        }
                    } else if (fmt == kIOReportFormatState &&
                               (ch == "GPU_CLTM" || ch.find("CLTM") != std::string::npos ||
                                subgrp.find("CLTM") != std::string::npos)) {
                        int32_t n_states = IOReportStateGetCount(item);
                        for (int32_t i = 0; i < n_states; ++i) {
                            std::string sname = cfstr_to_std(IOReportStateGetNameForIndex(item, i));
                            int64_t res = IOReportStateGetResidency(item, i);
                            if (res > 0) {
                                cltm_total_ticks += double(res);
                                // GPU_CLTM reports the thermal-cap P-state ceiling: the highest state (i == n_states - 1)
                                // and OFF/IDLE/NOMINAL/NONE are unthrottled; any lower active cap state is throttled.
                                bool is_max_unthrottled = (n_states > 1 && i == n_states - 1);
                                if (!is_max_unthrottled && sname != "OFF" && sname != "IDLE" && sname != "NONE" &&
                                    sname != "NOMINAL" && sname != "UNTHROTTLED") {
                                    cltm_throttled_ticks += double(res);
                                }
                            }
                        }
                    } else if (fmt == kIOReportFormatState &&
                               (ch == "AFRSTATE" || ch.find("AFR") != std::string::npos ||
                                subgrp.find("AFR") != std::string::npos)) {
                        int32_t n_states = IOReportStateGetCount(item);
                        for (int32_t i = 0; i < n_states; ++i) {
                            std::string sname = cfstr_to_std(IOReportStateGetNameForIndex(item, i));
                            int64_t res = IOReportStateGetResidency(item, i);
                            if (res > 0) {
                                afr_total_ticks += double(res);
                                if (sname != "OFF" && sname != "IDLE" && sname != "DOWN") {
                                    afr_active_ticks += double(res);
                                }
                            }
                        }
                    } else if (fmt == kIOReportFormatSimple &&
                               (subgrp.find("Throttler") != std::string::npos ||
                                ch.find("HWPI") != std::string::npos ||
                                ch.find("DPE") != std::string::npos ||
                                ch.find("IVDM") != std::string::npos)) {
                        int64_t raw = IOReportSimpleGetIntegerValue(item, 0);
                        if (raw > 0) {
                            gpu_throttle_events[ch] += raw;
                        }
                    } else if (subgrp.find("CDM") != std::string::npos || ch.find("CDM") != std::string::npos) {
                        if (fmt == kIOReportFormatSimple) {
                            int64_t raw = IOReportSimpleGetIntegerValue(item, 0);
                            if (raw > 0) gpu_cdm_submissions += raw;
                        } else if (fmt == kIOReportFormatState) {
                            int32_t n_states = IOReportStateGetCount(item);
                            for (int32_t i = 0; i < n_states; ++i) {
                                std::string sname = cfstr_to_std(IOReportStateGetNameForIndex(item, i));
                                int64_t res = IOReportStateGetResidency(item, i);
                                if (res > 0 && sname != "OFF" && sname != "IDLE") {
                                    gpu_cdm_submissions += res;
                                }
                            }
                        }
                    } else if (subgrp.find("Context Switch") != std::string::npos ||
                               ch.find("Context Switch") != std::string::npos) {
                        if (fmt == kIOReportFormatState) {
                            int32_t n_states = IOReportStateGetCount(item);
                            for (int32_t i = 0; i < n_states; ++i) {
                                std::string sname = cfstr_to_std(IOReportStateGetNameForIndex(item, i));
                                int64_t res = IOReportStateGetResidency(item, i);
                                if (res > 0) {
                                    gpu_ctx_switch_buckets[sname] += res;
                                }
                            }
                        } else if (fmt == kIOReportFormatSimple) {
                            int64_t raw = IOReportSimpleGetIntegerValue(item, 0);
                            if (raw > 0) gpu_ctx_switch_buckets[ch] += raw;
                        }
                    }
                } else if (grp == "CPU Stats" && fmt == kIOReportFormatState &&
                           (subgrp.find("CPU Complex Performance States") != std::string::npos ||
                            ch.rfind("PCPU", 0) == 0 || ch.rfind("ECPU", 0) == 0 || ch.rfind("MCPU", 0) == 0)) {
                    int32_t n_states = IOReportStateGetCount(item);
                    auto& ct = cpu_clusters[ch];
                    for (int32_t i = 0; i < n_states; ++i) {
                        std::string sname = cfstr_to_std(IOReportStateGetNameForIndex(item, i));
                        int64_t res = IOReportStateGetResidency(item, i);
                        if (res > 0) {
                            ct.total += double(res);
                            if (sname != "OFF" && sname != "IDLE" && sname != "DOWN") {
                                ct.active += double(res);
                            }
                        }
                    }
                }
                return 0;
            });
            CFRelease(delta);

            // Append 20ms time-series sample (bounded to kMaxTimeSeriesSamples via decimation)
            if (dt_slice >= 0.005) {
                IOAccelSnapshot ioa = read_ioaccelerator_stats();
                TimeSeriesSample smp;
                smp.t_ms = std::chrono::duration<double, std::milli>(now_tp - start_tp).count();
                smp.gpu_w = (s_gpu_j + s_gpu_sram_j) / dt_slice;
                smp.ane_w = s_ane_j / dt_slice;
                smp.cpu_w = s_cpu_j / dt_slice;
                smp.dram_w = s_dram_j / dt_slice;
                smp.gpu_act_pct = (s_gpu_tot > 0.0) ? (s_gpu_act / s_gpu_tot * 100.0) : 0.0;
                smp.gpu_mhz = (s_gpu_act > 0.0 && s_gpu_wmhz > 0.0) ? (s_gpu_wmhz / s_gpu_act) : 0.0;
                smp.ioaccel_in_use_mib = double(ioa.in_use_sys_mem) / (1024.0 * 1024.0);
                if (timeseries.size() >= kMaxTimeSeriesSamples) {
                    // Decimate by 2x in-place to preserve full-run curve within bounded size
                    std::vector<TimeSeriesSample> dec;
                    dec.reserve(kMaxTimeSeriesSamples / 2 + 1);
                    for (size_t i = 0; i < timeseries.size(); i += 2) {
                        dec.push_back(timeseries[i]);
                    }
                    timeseries.swap(dec);
                }
                timeseries.push_back(smp);
            }
        }
    }

    void stop_poller() {
        if (running.exchange(false)) {
            if (poller.joinable()) poller.join();
        }
    }
};

static int finalize_json_impl(TelemetryContext* ctx, char* out_buf, int buf_cap, bool include_timeseries) {
    ctx->stop_poller();
    ctx->accumulate_step();

    std::lock_guard<std::mutex> lk(ctx->mu);
    if (ctx->prev_sample) {
        CFRelease(ctx->prev_sample);
        ctx->prev_sample = nullptr;
    }
    auto end_tp = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(end_tp - ctx->start_tp).count();
    if (dt < 1e-6) dt = 1e-6;

    double cpu_j = ctx->cpu_j;
    double gpu_j = ctx->gpu_j;
    double gpu_sram_j = ctx->gpu_sram_j;
    double ane_j = ctx->ane_j;
    double dram_j = ctx->dram_j;

    NSMutableDictionary* raw_rails = [NSMutableDictionary dictionary];
    for (const auto& kv : ctx->rail_joules) {
        NSString* k = [NSString stringWithUTF8String:kv.first.c_str()];
        if (k) raw_rails[k] = @(kv.second / dt);
    }

    NSMutableDictionary* pstate_pct = [NSMutableDictionary dictionary];
    if (ctx->gpu_total_ticks > 0.0) {
        for (const auto& kv : ctx->pstate_ticks) {
            NSString* sk = [NSString stringWithUTF8String:kv.first.c_str()];
            if (sk) pstate_pct[sk] = @(double(kv.second) / ctx->gpu_total_ticks * 100.0);
        }
    }

    if (cpu_j == 0.0) {
        for (NSString* k in raw_rails) {
            if ([k hasSuffix:@"CPU"] || [k containsString:@"ECPU"] || [k containsString:@"PCPU"]) {
                if (![k containsString:@"SRAM"]) {
                    cpu_j += [raw_rails[k] doubleValue] * dt;
                }
            }
        }
    }
    if (gpu_j == 0.0 && raw_rails[@"GPU"]) {
        gpu_j = [raw_rails[@"GPU"] doubleValue] * dt;
    }
    if (raw_rails[@"DRAM0"] || raw_rails[@"DRAM"]) {
        double dj = 0.0;
        for (NSString* k in raw_rails) {
            if ([k hasPrefix:@"DRAM"]) dj += [raw_rails[k] doubleValue] * dt;
        }
        if (dj > 0.0) dram_j = dj;
    }

    double pkg_j = cpu_j + gpu_j + gpu_sram_j + ane_j + dram_j;
    double active_pct = (ctx->gpu_total_ticks > 0.0) ? (ctx->gpu_active_ticks / ctx->gpu_total_ticks * 100.0) : 0.0;
    double avg_mhz = (ctx->gpu_active_ticks > 0.0 && ctx->gpu_weighted_mhz > 0.0) ? (ctx->gpu_weighted_mhz / ctx->gpu_active_ticks) : 0.0;

    double cltm_pct = (ctx->cltm_total_ticks > 0.0) ? (ctx->cltm_throttled_ticks / ctx->cltm_total_ticks * 100.0) : 0.0;
    double afr_pct = (ctx->afr_total_ticks > 0.0) ? (ctx->afr_active_ticks / ctx->afr_total_ticks * 100.0) : 0.0;

    // Time-series summary stats (min/p10 GPU MHz, max GPU W)
    std::vector<double> active_mhz_vals;
    double max_gpu_w = 0.0;
    for (const auto& s : ctx->timeseries) {
        if (s.gpu_w > max_gpu_w) max_gpu_w = s.gpu_w;
        if (s.gpu_mhz > 50.0) active_mhz_vals.push_back(s.gpu_mhz);
    }
    double min_mhz = 0.0;
    double p10_mhz = 0.0;
    if (!active_mhz_vals.empty()) {
        std::sort(active_mhz_vals.begin(), active_mhz_vals.end());
        min_mhz = active_mhz_vals.front();
        size_t p10_idx = std::min(active_mhz_vals.size() - 1, size_t(active_mhz_vals.size() * 0.10));
        p10_mhz = active_mhz_vals[p10_idx];
    }

    IOAccelSnapshot ioa = read_ioaccelerator_stats();
    int64_t recovery_delta = std::max<int64_t>(0, ioa.recovery_count - ctx->ioaccel_start.recovery_count);

    // Mach proc_pid_rusage(RUSAGE_INFO_V6) delta
    rusage_info_v6 ri_end{};
    bool ri_end_ok = read_rusage_v6(ctx->target_pid, &ri_end);
    uint64_t instr_delta = 0, cycles_delta = 0, pinstr_delta = 0, pcycles_delta = 0;
    uint64_t disk_read_delta = 0, disk_write_delta = 0, ri_pageins_delta = 0;
    uint64_t phys_fp = 0, phys_fp_peak = 0, neural_fp = 0, neural_fp_peak = 0;
    if (ri_end_ok) {
        phys_fp = ri_end.ri_phys_footprint;
        phys_fp_peak = ri_end.ri_lifetime_max_phys_footprint;
        neural_fp = ri_end.ri_neural_footprint;
        neural_fp_peak = ri_end.ri_lifetime_max_neural_footprint;
        if (ctx->rusage_start_ok) {
            if (ri_end.ri_instructions >= ctx->rusage_start.ri_instructions)
                instr_delta = ri_end.ri_instructions - ctx->rusage_start.ri_instructions;
            if (ri_end.ri_cycles >= ctx->rusage_start.ri_cycles)
                cycles_delta = ri_end.ri_cycles - ctx->rusage_start.ri_cycles;
            if (ri_end.ri_pinstructions >= ctx->rusage_start.ri_pinstructions)
                pinstr_delta = ri_end.ri_pinstructions - ctx->rusage_start.ri_pinstructions;
            if (ri_end.ri_pcycles >= ctx->rusage_start.ri_pcycles)
                pcycles_delta = ri_end.ri_pcycles - ctx->rusage_start.ri_pcycles;
            if (ri_end.ri_diskio_bytesread >= ctx->rusage_start.ri_diskio_bytesread)
                disk_read_delta = ri_end.ri_diskio_bytesread - ctx->rusage_start.ri_diskio_bytesread;
            if (ri_end.ri_diskio_byteswritten >= ctx->rusage_start.ri_diskio_byteswritten)
                disk_write_delta = ri_end.ri_diskio_byteswritten - ctx->rusage_start.ri_diskio_byteswritten;
            if (ri_end.ri_pageins >= ctx->rusage_start.ri_pageins)
                ri_pageins_delta = ri_end.ri_pageins - ctx->rusage_start.ri_pageins;
        }
    }
    double cpu_ipc = (cycles_delta > 0) ? (double(instr_delta) / double(cycles_delta)) : 0.0;
    double pcore_ipc = (pcycles_delta > 0) ? (double(pinstr_delta) / double(pcycles_delta)) : 0.0;

    TaskVMSnapshot tvm = (ctx->target_pid == getpid()) ? read_self_task_vm_info() : TaskVMSnapshot{};

    NSMutableArray* freq_table = [NSMutableArray array];
    for (double f : ctx->gpu_freqs_mhz) [freq_table addObject:@(f)];

    NSMutableDictionary* throttle_dict = [NSMutableDictionary dictionary];
    int64_t throttle_total = 0;
    for (const auto& kv : ctx->gpu_throttle_events) {
        NSString* k = [NSString stringWithUTF8String:kv.first.c_str()];
        if (k) throttle_dict[k] = @(kv.second);
        throttle_total += kv.second;
    }

    NSMutableDictionary* ctx_sw_dict = [NSMutableDictionary dictionary];
    for (const auto& kv : ctx->gpu_ctx_switch_buckets) {
        NSString* k = [NSString stringWithUTF8String:kv.first.c_str()];
        if (k) ctx_sw_dict[k] = @(kv.second);
    }

    NSMutableDictionary* cpu_clust_dict = [NSMutableDictionary dictionary];
    for (const auto& kv : ctx->cpu_clusters) {
        if (kv.second.total > 0.0) {
            NSString* k = [NSString stringWithUTF8String:kv.first.c_str()];
            if (k) cpu_clust_dict[k] = @(kv.second.active / kv.second.total * 100.0);
        }
    }

    NSMutableDictionary* payload = [NSMutableDictionary dictionaryWithDictionary:@{
        @"elapsed_sec": @(dt),
        @"cpu_watts": @(cpu_j / dt),
        @"gpu_watts": @((gpu_j + gpu_sram_j) / dt),
        @"gpu_core_watts": @(gpu_j / dt),
        @"gpu_sram_watts": @(gpu_sram_j / dt),
        @"ane_watts": @(ane_j / dt),
        @"dram_watts": @(dram_j / dt),
        @"package_watts": @(pkg_j / dt),
        @"cpu_joules": @(cpu_j),
        @"gpu_joules": @(gpu_j + gpu_sram_j),
        @"dram_joules": @(dram_j),
        @"package_joules": @(pkg_j),
        @"gpu_active_residency_pct": @(active_pct),
        @"gpu_avg_freq_mhz": @(avg_mhz),
        @"gpu_min_freq_mhz": @(min_mhz),
        @"gpu_p10_freq_mhz": @(p10_mhz),
        @"gpu_max_watts": @(max_gpu_w),
        @"gpu_dvfs_table_mhz": freq_table,
        @"gpu_pstates_pct": pstate_pct,
        @"gpu_thermal_throttled_pct": @(cltm_pct),
        @"afr_active_pct": @(afr_pct),
        @"gpu_throttle_events": throttle_dict,
        @"gpu_throttle_events_total": @(throttle_total),
        @"gpu_cdm_submissions": @(ctx->gpu_cdm_submissions),
        @"gpu_ctx_switch_buckets": ctx_sw_dict,
        @"cpu_cluster_active_pct": cpu_clust_dict,
        @"ioaccel_device_util_pct": @(ioa.device_util_pct),
        @"ioaccel_renderer_util_pct": @(ioa.renderer_util_pct),
        @"ioaccel_tiler_util_pct": @(ioa.tiler_util_pct),
        @"ioaccel_alloc_sys_bytes": @(ioa.alloc_sys_mem),
        @"ioaccel_in_use_bytes": @(ioa.in_use_sys_mem),
        @"ioaccel_driver_bytes": @(ioa.driver_sys_mem),
        @"ioaccel_pb_bytes": @(ioa.pb_size),
        @"ioaccel_tiled_scene_bytes": @(ioa.tiled_scene_bytes),
        @"ioaccel_recovery_delta": @(recovery_delta),
        @"phys_footprint_bytes": @(phys_fp),
        @"phys_footprint_peak_bytes": @(phys_fp_peak),
        @"neural_footprint_bytes": @(neural_fp),
        @"neural_footprint_peak_bytes": @(neural_fp_peak),
        @"cpu_instructions_delta": @(instr_delta),
        @"cpu_cycles_delta": @(cycles_delta),
        @"cpu_ipc": @(cpu_ipc),
        @"pcore_ipc": @(pcore_ipc),
        @"disk_bytes_read_delta": @(disk_read_delta),
        @"disk_bytes_written_delta": @(disk_write_delta),
        @"ri_pageins_delta": @(ri_pageins_delta),
        @"task_vm_compressed_bytes": @(tvm.compressed),
        @"task_vm_internal_bytes": @(tvm.internal),
        @"task_vm_external_bytes": @(tvm.external),
        @"task_vm_reusable_bytes": @(tvm.reusable),
        @"task_vm_ledger_graphics_bytes": @(tvm.ledger_graphics),
        @"timeseries_count": @(ctx->timeseries.size()),
        @"raw_rail_watts": raw_rails,
    }];

    if (include_timeseries && !ctx->timeseries.empty()) {
        // Cap serialized timeseries to at most 400 evenly-spaced points so JSON stays compact
        size_t n = ctx->timeseries.size();
        size_t stride = (n > 400) ? ((n + 399) / 400) : 1;
        NSMutableArray* ts_arr = [NSMutableArray arrayWithCapacity:(n / stride + 1)];
        for (size_t i = 0; i < n; i += stride) {
            const auto& s = ctx->timeseries[i];
            [ts_arr addObject:@{
                @"t_ms": @(std::round(s.t_ms * 10.0) / 10.0),
                @"gpu_w": @(std::round(s.gpu_w * 100.0) / 100.0),
                @"ane_w": @(std::round(s.ane_w * 100.0) / 100.0),
                @"cpu_w": @(std::round(s.cpu_w * 100.0) / 100.0),
                @"dram_w": @(std::round(s.dram_w * 100.0) / 100.0),
                @"gpu_mhz": @(std::round(s.gpu_mhz * 10.0) / 10.0),
                @"gpu_act_pct": @(std::round(s.gpu_act_pct * 10.0) / 10.0),
                @"ioaccel_in_use_mib": @(std::round(s.ioaccel_in_use_mib * 10.0) / 10.0),
            }];
        }
        payload[@"timeseries"] = ts_arr;
    }

    NSError* err = nil;
    NSData* json_data = [NSJSONSerialization dataWithJSONObject:payload options:0 error:&err];
    if (!json_data || err) return -4;
    if ((int)json_data.length + 1 > buf_cap) {
        // Fallback: drop timeseries if caller supplied a smaller legacy buffer
        [payload removeObjectForKey:@"timeseries"];
        json_data = [NSJSONSerialization dataWithJSONObject:payload options:0 error:&err];
        if (!json_data || err) return -4;
        if ((int)json_data.length + 1 > buf_cap) return -5;
    }

    std::memcpy(out_buf, json_data.bytes, json_data.length);
    out_buf[json_data.length] = '\0';
    return (int)json_data.length;
}

}  // namespace

extern "C" {

void* silicon_telemetry_create() {
    @autoreleasepool {
        CFDictionaryRef energy_ch = IOReportCopyChannelsInGroup(CFSTR("Energy Model"), nullptr, 0, 0, 0);
        CFDictionaryRef gpu_ch = IOReportCopyChannelsInGroup(CFSTR("GPU Stats"), nullptr, 0, 0, 0);
        CFDictionaryRef cpu_ch = IOReportCopyChannelsInGroup(CFSTR("CPU Stats"), nullptr, 0, 0, 0);
        if (!energy_ch) {
            if (gpu_ch) CFRelease(gpu_ch);
            if (cpu_ch) CFRelease(cpu_ch);
            return nullptr;
        }

        CFMutableDictionaryRef merged = CFDictionaryCreateMutableCopy(kCFAllocatorDefault, 0, energy_ch);
        CFRelease(energy_ch);
        if (gpu_ch) {
            IOReportMergeChannels(merged, gpu_ch, nullptr);
            CFRelease(gpu_ch);
        }
        if (cpu_ch) {
            IOReportMergeChannels(merged, cpu_ch, nullptr);
            CFRelease(cpu_ch);
        }

        auto* ctx = new TelemetryContext();
        ctx->gpu_freqs_mhz = read_gpu_dvfs_freqs_mhz();
        ctx->sub = IOReportCreateSubscription(nullptr, merged, &ctx->subbed_channels, 0, nullptr);
        CFRelease(merged);

        if (!ctx->sub || !ctx->subbed_channels) {
            if (ctx->subbed_channels) CFRelease(ctx->subbed_channels);
            delete ctx;
            return nullptr;
        }
        return ctx;
    }
}

void silicon_telemetry_begin_ex(void* handle, int target_pid) {
    if (!handle) return;
    @autoreleasepool {
        auto* ctx = static_cast<TelemetryContext*>(handle);
        ctx->stop_poller();
        {
            std::lock_guard<std::mutex> lk(ctx->mu);
            if (ctx->prev_sample) {
                CFRelease(ctx->prev_sample);
                ctx->prev_sample = nullptr;
            }
            ctx->reset_accumulators();
            ctx->target_pid = (target_pid > 0) ? target_pid : getpid();
            ctx->rusage_start_ok = read_rusage_v6(ctx->target_pid, &ctx->rusage_start);
            ctx->ioaccel_start = read_ioaccelerator_stats();
            ctx->start_tp = std::chrono::steady_clock::now();
            ctx->last_step_tp = ctx->start_tp;
            ctx->prev_sample = IOReportCreateSamples(ctx->sub, ctx->subbed_channels, nullptr);
        }
        ctx->running.store(true);
        ctx->poller = std::thread([ctx]() {
            while (ctx->running.load(std::memory_order_relaxed)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                if (!ctx->running.load(std::memory_order_relaxed)) break;
                ctx->accumulate_step();
            }
        });
    }
}

void silicon_telemetry_begin(void* handle) {
    silicon_telemetry_begin_ex(handle, getpid());
}

int silicon_telemetry_end_json(void* handle, char* out_buf, int buf_cap) {
    if (!handle || !out_buf || buf_cap <= 64) return -1;
    @autoreleasepool {
        auto* ctx = static_cast<TelemetryContext*>(handle);
        return finalize_json_impl(ctx, out_buf, buf_cap, false);
    }
}

int silicon_telemetry_end_json_ex(void* handle, char* out_buf, int buf_cap, int include_timeseries) {
    if (!handle || !out_buf || buf_cap <= 64) return -1;
    @autoreleasepool {
        auto* ctx = static_cast<TelemetryContext*>(handle);
        return finalize_json_impl(ctx, out_buf, buf_cap, include_timeseries != 0);
    }
}

int silicon_rusage_snapshot_json(int pid, char* out_buf, int buf_cap) {
    if (pid <= 0 || !out_buf || buf_cap <= 64) return -1;
    @autoreleasepool {
        rusage_info_v6 ri{};
        if (!read_rusage_v6(pid, &ri)) return -2;
        NSDictionary* d = @{
            @"pid": @(pid),
            @"phys_footprint_bytes": @(ri.ri_phys_footprint),
            @"phys_footprint_peak_bytes": @(ri.ri_lifetime_max_phys_footprint),
            @"neural_footprint_bytes": @(ri.ri_neural_footprint),
            @"neural_footprint_peak_bytes": @(ri.ri_lifetime_max_neural_footprint),
            @"instructions": @(ri.ri_instructions),
            @"cycles": @(ri.ri_cycles),
            @"pinstructions": @(ri.ri_pinstructions),
            @"pcycles": @(ri.ri_pcycles),
            @"disk_bytes_read": @(ri.ri_diskio_bytesread),
            @"disk_bytes_written": @(ri.ri_diskio_byteswritten),
            @"pageins": @(ri.ri_pageins),
        };
        NSError* err = nil;
        NSData* jd = [NSJSONSerialization dataWithJSONObject:d options:0 error:&err];
        if (!jd || err || (int)jd.length + 1 > buf_cap) return -3;
        std::memcpy(out_buf, jd.bytes, jd.length);
        out_buf[jd.length] = '\0';
        return (int)jd.length;
    }
}

void silicon_telemetry_destroy(void* handle) {
    if (!handle) return;
    auto* ctx = static_cast<TelemetryContext*>(handle);
    ctx->stop_poller();
    if (ctx->prev_sample) CFRelease(ctx->prev_sample);
    if (ctx->subbed_channels) CFRelease(ctx->subbed_channels);
    if (ctx->sub) CFRelease((CFTypeRef)ctx->sub);
    delete ctx;
}

}  // extern "C"
