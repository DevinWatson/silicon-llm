// Zero-sudo Apple Silicon (M5 Max / T6050) Hardware Power, GPU Residency & DVFS Clock Monitor
// Uses macOS libIOReport.dylib ("Energy Model" + "GPU Stats") and IOKit IOAccelerator / pmgr.

#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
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
    // Trim whitespace from unit label (e.g. "mJ ", "uJ", "nJ", "J")
    std::string u;
    for (char ch : unit) {
        if (ch != ' ' && ch != '\t') u.push_back(ch);
    }
    if (u == "nJ") return double(raw_val) * 1e-9;
    if (u == "uJ") return double(raw_val) * 1e-6;
    if (u == "mJ") return double(raw_val) * 1e-3;
    if (u == "J")  return double(raw_val);
    // Default fallback on Apple Silicon Energy Model if unlabelled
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
            // Check voltage-states9 (GPU on M-series) and voltage-states8 fallback
            const CFStringRef keys[2] = {CFSTR("voltage-states9"), CFSTR("voltage-states8")};
            for (int ki = 0; ki < 2 && freqs_mhz.empty(); ++ki) {
                CFTypeRef prop = IORegistryEntryCreateCFProperty(entry, keys[ki], kCFAllocatorDefault, 0);
                if (prop && CFGetTypeID(prop) == CFDataGetTypeID()) {
                    CFDataRef data = (CFDataRef)prop;
                    CFIndex len = CFDataGetLength(data);
                    const uint8_t* ptr = CFDataGetBytePtr(data);
                    // Each entry is (uint32_t freq_hz_or_khz, uint32_t voltage_mv) = 8 bytes
                    for (CFIndex off = 0; off + 8 <= len; off += 8) {
                        uint32_t raw_f = 0;
                        std::memcpy(&raw_f, ptr + off, sizeof(uint32_t));
                        if (raw_f > 0) {
                            // Apple Silicon pmgr stores GPU frequencies in Hz (> 10^8) or kHz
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
    int64_t in_use_sys_mem = 0;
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
            NSNumber* du = perf[@"Device Utilization %"];
            NSNumber* ru = perf[@"Renderer Utilization %"];
            NSNumber* tu = perf[@"Tiler Utilization %"];
            NSNumber* mem = perf[@"In use system memory"];
            if (du) out.device_util_pct = [du intValue];
            if (ru) out.renderer_util_pct = [ru intValue];
            if (tu) out.tiler_util_pct = [tu intValue];
            if (mem) out.in_use_sys_mem = [mem longLongValue];
        }
        CFRelease(props);
    }
    IOObjectRelease(svc);
    return out;
}

struct TelemetryContext {
    IOReportSubscriptionRef sub = nullptr;
    CFMutableDictionaryRef subbed_channels = nullptr;
    CFDictionaryRef prev_sample = nullptr;
    std::chrono::steady_clock::time_point start_tp;
    std::vector<double> gpu_freqs_mhz;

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
    std::unordered_map<std::string, double> rail_joules;
    std::unordered_map<std::string, int64_t> pstate_ticks;

    void reset_accumulators() {
        cpu_j = gpu_j = gpu_sram_j = ane_j = dram_j = 0.0;
        gpu_active_ticks = gpu_total_ticks = gpu_weighted_mhz = 0.0;
        rail_joules.clear();
        pstate_ticks.clear();
    }

    void accumulate_step() {
        @autoreleasepool {
            std::lock_guard<std::mutex> lk(mu);
            if (!prev_sample) return;
            CFDictionaryRef curr = IOReportCreateSamples(sub, subbed_channels, nullptr);
            if (!curr) return;
            CFDictionaryRef delta = IOReportCreateSamplesDelta(prev_sample, curr, nullptr);
            CFRelease(prev_sample);
            prev_sample = curr;
            if (!delta) return;

            IOReportIterate(delta, ^int(CFDictionaryRef item) {
                std::string grp = cfstr_to_std(IOReportChannelGetGroup(item));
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
                        } else if (ch == "GPU Energy") {
                            gpu_j += j;
                        } else if (ch == "GPU SRAM" || ch == "GPU SRAM0" || ch == "GPU SRAM1") {
                            gpu_sram_j += j;
                        } else if (ch.rfind("ANE", 0) == 0) {
                            ane_j += j;
                        } else if (ch.rfind("DRAM", 0) == 0 || ch.rfind("DCS", 0) == 0) {
                            dram_j += j;
                        }
                    }
                } else if (grp == "GPU Stats" && fmt == kIOReportFormatState && ch == "GPUPH") {
                    int32_t n_states = IOReportStateGetCount(item);
                    int active_p_idx = 0;
                    for (int32_t i = 0; i < n_states; ++i) {
                        std::string sname = cfstr_to_std(IOReportStateGetNameForIndex(item, i));
                        int64_t res = IOReportStateGetResidency(item, i);
                        if (res > 0) {
                            pstate_ticks[sname] += res;
                            gpu_total_ticks += double(res);
                        }
                        if (sname != "OFF" && sname != "IDLE" && sname != "DOWN") {
                            if (res > 0) {
                                gpu_active_ticks += double(res);
                                if (active_p_idx < int(gpu_freqs_mhz.size())) {
                                    gpu_weighted_mhz += double(res) * gpu_freqs_mhz[active_p_idx];
                                }
                            }
                            active_p_idx++;
                        }
                    }
                }
                return 0;
            });
            CFRelease(delta);
        }
    }

    void stop_poller() {
        if (running.exchange(false)) {
            if (poller.joinable()) poller.join();
        }
    }
};

}  // namespace

extern "C" {

void* silicon_telemetry_create() {
    @autoreleasepool {
        CFDictionaryRef energy_ch = IOReportCopyChannelsInGroup(CFSTR("Energy Model"), nullptr, 0, 0, 0);
        CFDictionaryRef gpu_ch = IOReportCopyChannelsInGroup(CFSTR("GPU Stats"), nullptr, 0, 0, 0);
        if (!energy_ch) {
            if (gpu_ch) CFRelease(gpu_ch);
            return nullptr;
        }

        CFMutableDictionaryRef merged = CFDictionaryCreateMutableCopy(kCFAllocatorDefault, 0, energy_ch);
        CFRelease(energy_ch);
        if (gpu_ch) {
            IOReportMergeChannels(merged, gpu_ch, nullptr);
            CFRelease(gpu_ch);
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

void silicon_telemetry_begin(void* handle) {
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
            ctx->start_tp = std::chrono::steady_clock::now();
            ctx->prev_sample = IOReportCreateSamples(ctx->sub, ctx->subbed_channels, nullptr);
        }
        ctx->running.store(true);
        // 20 ms background integration prevents 32-bit nanojoule wraparound (2^32 nJ = 4.295 J = 53 ms @ 80W)!
        ctx->poller = std::thread([ctx]() {
            while (ctx->running.load(std::memory_order_relaxed)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                if (!ctx->running.load(std::memory_order_relaxed)) break;
                ctx->accumulate_step();
            }
        });
    }
}

int silicon_telemetry_end_json(void* handle, char* out_buf, int buf_cap) {
    if (!handle || !out_buf || buf_cap <= 64) return -1;
    @autoreleasepool {
        auto* ctx = static_cast<TelemetryContext*>(handle);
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
            raw_rails[k] = @(kv.second / dt);
        }

        NSMutableDictionary* pstate_pct = [NSMutableDictionary dictionary];
        if (ctx->gpu_total_ticks > 0.0) {
            for (const auto& kv : ctx->pstate_ticks) {
                NSString* sk = [NSString stringWithUTF8String:kv.first.c_str()];
                pstate_pct[sk] = @(double(kv.second) / ctx->gpu_total_ticks * 100.0);
            }
        }

        // Fallback if a chip names CPU clusters individually without "CPU Energy" summary channel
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
        // Avoid double counting DRAM if both "DRAM" and "DCS" exist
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

        IOAccelSnapshot ioa = read_ioaccelerator_stats();

        NSMutableArray* freq_table = [NSMutableArray array];
        for (double f : ctx->gpu_freqs_mhz) [freq_table addObject:@(f)];

        NSDictionary* payload = @{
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
            @"gpu_dvfs_table_mhz": freq_table,
            @"gpu_pstates_pct": pstate_pct,
            @"ioaccel_device_util_pct": @(ioa.device_util_pct),
            @"ioaccel_renderer_util_pct": @(ioa.renderer_util_pct),
            @"ioaccel_in_use_bytes": @(ioa.in_use_sys_mem),
            @"raw_rail_watts": raw_rails,
        };

        NSError* err = nil;
        NSData* json_data = [NSJSONSerialization dataWithJSONObject:payload options:0 error:&err];
        if (!json_data || err) return -4;
        if ((int)json_data.length + 1 > buf_cap) return -5;

        std::memcpy(out_buf, json_data.bytes, json_data.length);
        out_buf[json_data.length] = '\0';
        return (int)json_data.length;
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
