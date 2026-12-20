// Native Objective-C++ Core ML 16-Core Apple Neural Engine (ANE) Bridge (`libane_eagle.dylib`)
// Executes compiled `.mlmodelc` neural draft heads directly on `<MLNeuralEngineComputeDevice>`
// (`MLComputeUnitsCPUAndNeuralEngine`) with pre-allocated reusable FP16 MLMultiArrays.
//
// APIs:
//   - Legacy synchronous single-output ABI (unchanged): ane_model_load / ane_model_predict_fp16 / ane_model_free
//   - EAGLE ABI: ane_eagle_load / ane_eagle_step_fp16 (S=1) / ane_eagle_step_batch_fp16 (S>1 tree candidates
//     in ONE ANE dispatch) / ane_eagle_free, with optional second output "z" (draft-vocab logits)
//   - Non-blocking async ABI: ane_eagle_submit_async / ane_eagle_poll_async / ane_eagle_wait_async run the
//     Core ML prediction on a dedicated serial QOS_CLASS_USER_INTERACTIVE GCD queue so the ANE computes while
//     the caller thread keeps the Metal 4 GPU busy (target tree verification).
//
// Tensor layout everywhere: channel-major FP16 [C, S] (Core ML NeuralNetwork [C, 1, S] blobs). Input name "x",
// outputs "y" (hidden / primary) and optional "z" (secondary, e.g. draft-vocab logits).

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <dispatch/dispatch.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>

struct ANEHandle {
    MLModel* model = nil;
    MLMultiArray* in_arr = nil;
    MLFeatureValue* in_fv = nil;
    MLDictionaryFeatureProvider* in_provider = nil;
    MLPredictionOptions* pred_opts = nil;
    NSString* in_key = nil;
    NSString* out_key = nil;
    int cached_c = 0;
    int cached_s = 0;

    // Async worker state
    dispatch_queue_t queue = nil;
    dispatch_semaphore_t done = nil;
    std::atomic<int> in_flight{0};
    int last_rc = 0;
    double last_ane_ms = 0.0;
    double total_ane_ms = 0.0;
    long long n_predicts = 0;
    std::chrono::steady_clock::time_point submit_t{};
};

namespace {

inline double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

int ensure_input(ANEHandle* h, const char* in_name, int c_in, int s_in) {
    NSString* req_key = [NSString stringWithUTF8String:in_name];
    if (h->in_arr && h->in_provider && h->cached_c == c_in && h->cached_s == s_in &&
        h->in_key && [h->in_key isEqualToString:req_key]) {
        return 0;
    }
    NSError* err = nil;
    NSArray<NSNumber*>* shape = @[@(c_in), @(1), @(s_in)];
    h->in_arr = [[MLMultiArray alloc] initWithShape:shape dataType:MLMultiArrayDataTypeFloat16 error:&err];
    if (!h->in_arr || err) {
        NSLog(@"[libane_eagle] MLMultiArray alloc error: %@", err);
        return -2;
    }
    h->in_key = req_key;
    h->in_fv = [MLFeatureValue featureValueWithMultiArray:h->in_arr];
    h->in_provider = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{h->in_key : h->in_fv} error:&err];
    if (!h->in_provider || err) {
        NSLog(@"[libane_eagle] MLDictionaryFeatureProvider alloc error: %@", err);
        return -3;
    }
    if (!h->pred_opts) {
        h->pred_opts = [[MLPredictionOptions alloc] init];
    }
    h->cached_c = c_in;
    h->cached_s = s_in;
    return 0;
}

// Respect CoreML ANE DMA channel strides (MLMultiArray may pad the last dim to 32/64B on ANE!)
void copy_in(ANEHandle* h, const uint16_t* src, int c_in, int s_in) {
    const int64_t stride_c = [h->in_arr.strides[0] longLongValue];
    uint16_t* dst = reinterpret_cast<uint16_t*>(h->in_arr.dataPointer);
    if (stride_c == s_in) {
        std::memcpy(dst, src, static_cast<size_t>(c_in) * s_in * sizeof(uint16_t));
    } else {
        for (int c = 0; c < c_in; ++c) {
            std::memcpy(dst + c * stride_c, src + static_cast<size_t>(c) * s_in, static_cast<size_t>(s_in) * sizeof(uint16_t));
        }
    }
}

int copy_out(MLMultiArray* arr, uint16_t* dst, int c_out, int s_out) {
    if (!arr) return -5;
    const int64_t stride_c = [arr.strides[0] longLongValue];
    if (arr.dataType == MLMultiArrayDataTypeFloat16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(arr.dataPointer);
        if (stride_c == s_out) {
            std::memcpy(dst, src, static_cast<size_t>(c_out) * s_out * sizeof(uint16_t));
        } else {
            for (int c = 0; c < c_out; ++c) {
                std::memcpy(dst + static_cast<size_t>(c) * s_out, src + c * stride_c, static_cast<size_t>(s_out) * sizeof(uint16_t));
            }
        }
        return 0;
    }
    if (arr.dataType == MLMultiArrayDataTypeFloat32) {
        const float* src = reinterpret_cast<const float*>(arr.dataPointer);
        __fp16* d = reinterpret_cast<__fp16*>(dst);
        for (int c = 0; c < c_out; ++c) {
            for (int s = 0; s < s_out; ++s) {
                d[static_cast<size_t>(c) * s_out + s] = static_cast<__fp16>(src[c * stride_c + s]);
            }
        }
        return 0;
    }
    return -6;
}

// Runs one prediction from the already-filled h->in_arr using cached feature provider (zero per-call ObjC alloc).
int run_predict(ANEHandle* h, uint16_t* y, int c_y, uint16_t* z, int c_z, int S) {
    @autoreleasepool {
        auto t0 = std::chrono::steady_clock::now();
        NSError* err = nil;
        id<MLFeatureProvider> res = [h->model predictionFromFeatures:h->in_provider options:h->pred_opts error:&err];
        if (!res || err) {
            NSLog(@"[libane_eagle] prediction error: %@", err);
            return -4;
        }
        int rc = 0;
        if (y) rc = copy_out([res featureValueForName:@"y"].multiArrayValue, y, c_y, S);
        if (rc == 0 && z) rc = copy_out([res featureValueForName:@"z"].multiArrayValue, z, c_z, S);
        h->last_ane_ms = ms_since(t0);
        h->total_ane_ms += h->last_ane_ms;
        h->n_predicts += 1;
        return rc;
    }
}

}  // namespace

extern "C" {

// compute_units: 0 = all, 1 = cpuAndNeuralEngine (force ANE, never touch GPU!), 2 = cpuOnly
void* ane_model_load(const char* mlmodelc_path, int compute_units) {
    @autoreleasepool {
        if (!mlmodelc_path) return nullptr;
        NSString* pathStr = [NSString stringWithUTF8String:mlmodelc_path];
        NSURL* url = [NSURL fileURLWithPath:pathStr];
        MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
        if (compute_units == 1) {
            cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        } else if (compute_units == 2) {
            cfg.computeUnits = MLComputeUnitsCPUOnly;
        } else {
            cfg.computeUnits = MLComputeUnitsAll;
        }
        NSError* err = nil;
        MLModel* m = [MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
        if (!m || err) {
            NSLog(@"[libane_eagle] Failed to load %@: %@", pathStr, err);
            return nullptr;
        }
        auto* h = new ANEHandle();
        h->model = m;
        dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
            DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0
        );
        h->queue = dispatch_queue_create("ai.silicon.ane_eagle.worker", attr);
        h->done = dispatch_semaphore_create(0);
        return reinterpret_cast<void*>(h);
    }
}

int ane_model_predict_fp16(
    void* handle,
    const char* in_name,
    const uint16_t* in_fp16,
    int c_in,
    int s_in,
    const char* out_name,
    uint16_t* out_fp16,
    int c_out,
    int s_out
) {
    @autoreleasepool {
        if (!handle || !in_name || !in_fp16 || !out_name || !out_fp16) return -1;
        auto* h = reinterpret_cast<ANEHandle*>(handle);
        if (h->in_flight.load()) return -7;
        int rc = ensure_input(h, in_name, c_in, s_in);
        if (rc != 0) return rc;
        if (!h->out_key || ![h->out_key isEqualToString:[NSString stringWithUTF8String:out_name]]) {
            h->out_key = [NSString stringWithUTF8String:out_name];
        }
        copy_in(h, in_fp16, c_in, s_in);

        NSError* err = nil;
        MLDictionaryFeatureProvider* provider = [[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{h->in_key : [MLFeatureValue featureValueWithMultiArray:h->in_arr]}
                         error:&err];
        if (!provider || err) return -3;
        id<MLFeatureProvider> res = [h->model predictionFromFeatures:provider error:&err];
        if (!res || err) {
            NSLog(@"[libane_eagle] prediction error: %@", err);
            return -4;
        }
        return copy_out([res featureValueForName:h->out_key].multiArrayValue, out_fp16, c_out, s_out);
    }
}

void ane_model_free(void* handle) {
    @autoreleasepool {
        if (!handle) return;
        auto* h = reinterpret_cast<ANEHandle*>(handle);
        if (h->in_flight.load()) {
            dispatch_semaphore_wait(h->done, DISPATCH_TIME_FOREVER);
            h->in_flight.store(0);
        }
        h->in_arr = nil;
        h->in_fv = nil;
        h->in_provider = nil;
        h->pred_opts = nil;
        h->model = nil;
        h->in_key = nil;
        h->out_key = nil;
        h->queue = nil;
        h->done = nil;
        delete h;
    }
}

// ---------------------------------------------------------------------------------------------
// EAGLE ABI (input "x" [c_in, S]; outputs "y" [c_y, S] and optional "z" [c_z, S])
// ---------------------------------------------------------------------------------------------
void* ane_eagle_load(const char* mlmodelc_path, int compute_units) {
    return ane_model_load(mlmodelc_path, compute_units);
}

void ane_eagle_free(void* handle) {
    ane_model_free(handle);
}

int ane_eagle_step_batch_fp16(
    void* handle, const uint16_t* x, int c_in, int S, uint16_t* y, int c_y, uint16_t* z, int c_z
) {
    @autoreleasepool {
        if (!handle || !x || S <= 0 || (!y && !z)) return -1;
        auto* h = reinterpret_cast<ANEHandle*>(handle);
        if (h->in_flight.load()) return -7;
        int rc = ensure_input(h, "x", c_in, S);
        if (rc != 0) return rc;
        copy_in(h, x, c_in, S);
        return run_predict(h, y, c_y, z, c_z, S);
    }
}

int ane_eagle_step_fp16(void* handle, const uint16_t* x, int c_in, uint16_t* y, int c_y, uint16_t* z, int c_z) {
    return ane_eagle_step_batch_fp16(handle, x, c_in, 1, y, c_y, z, c_z);
}

// Non-blocking: copies `x` immediately (caller may reuse it), then the dedicated worker queue runs the ANE
// prediction and writes into caller-owned `y` / `z` (must stay alive until ane_eagle_wait_async returns).
int ane_eagle_submit_async(
    void* handle, const uint16_t* x, int c_in, int S, uint16_t* y, int c_y, uint16_t* z, int c_z
) {
    @autoreleasepool {
        if (!handle || !x || S <= 0 || (!y && !z)) return -1;
        auto* h = reinterpret_cast<ANEHandle*>(handle);
        if (h->in_flight.load()) {
            // Serialize: one in-flight request per handle (the input MLMultiArray is reused).
            dispatch_semaphore_wait(h->done, DISPATCH_TIME_FOREVER);
            h->in_flight.store(0);
        }
        int rc = ensure_input(h, "x", c_in, S);
        if (rc != 0) return rc;
        copy_in(h, x, c_in, S);
        h->in_flight.store(1);
        h->submit_t = std::chrono::steady_clock::now();
        dispatch_async(h->queue, ^{
            h->last_rc = run_predict(h, y, c_y, z, c_z, S);
            dispatch_semaphore_signal(h->done);
        });
        return 0;
    }
}

// 1 = finished (result ready, call wait to collect), 0 = still running on ANE, -1 = nothing in flight
int ane_eagle_poll_async(void* handle) {
    if (!handle) return -1;
    auto* h = reinterpret_cast<ANEHandle*>(handle);
    if (!h->in_flight.load()) return -1;
    if (dispatch_semaphore_wait(h->done, DISPATCH_TIME_NOW) == 0) {
        dispatch_semaphore_signal(h->done);  // put the token back for wait()
        return 1;
    }
    return 0;
}

// Blocks until the in-flight prediction completes. out_ane_ms = pure Core ML predict time on the worker;
// out_wait_ms = how long THIS call blocked (0 when the ANE finished while the caller was busy on the GPU).
int ane_eagle_wait_async(void* handle, double* out_ane_ms, double* out_wait_ms) {
    if (!handle) return -1;
    auto* h = reinterpret_cast<ANEHandle*>(handle);
    if (!h->in_flight.load()) return -8;
    auto t0 = std::chrono::steady_clock::now();
    dispatch_semaphore_wait(h->done, DISPATCH_TIME_FOREVER);
    h->in_flight.store(0);
    if (out_wait_ms) *out_wait_ms = ms_since(t0);
    if (out_ane_ms) *out_ane_ms = h->last_ane_ms;
    return h->last_rc;
}

// Cumulative stats: total ANE predict ms and count
double ane_eagle_total_ane_ms(void* handle, long long* out_count) {
    if (!handle) return 0.0;
    auto* h = reinterpret_cast<ANEHandle*>(handle);
    if (out_count) *out_count = h->n_predicts;
    return h->total_ane_ms;
}

// Compile a raw .mlmodel / .mlpackage to `<out_dir>/<stem>.mlmodelc` via CoreML.framework
// (works on CommandLineTools-only Macs without Xcode.app's coremlcompiler CLI installed).
int ane_compile_mlmodel(const char* mlmodel_path, const char* out_dir) {
    @autoreleasepool {
        if (!mlmodel_path || !out_dir) return -1;
        NSURL* src_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:mlmodel_path]];
        NSError* err = nil;
        NSURL* compiled_tmp = [MLModel compileModelAtURL:src_url error:&err];
        if (!compiled_tmp || err) {
            NSLog(@"[libane_eagle] compileModelAtURL error: %@", err);
            return -2;
        }
        NSString* stem = [[src_url lastPathComponent] stringByDeletingPathExtension];
        NSString* dst_dir = [NSString stringWithUTF8String:out_dir];
        NSFileManager* fm = [NSFileManager defaultManager];
        [fm createDirectoryAtPath:dst_dir withIntermediateDirectories:YES attributes:nil error:nil];
        NSString* dst_path = [dst_dir stringByAppendingPathComponent:[stem stringByAppendingPathExtension:@"mlmodelc"]];
        [fm removeItemAtPath:dst_path error:nil];
        if (![fm moveItemAtPath:[compiled_tmp path] toPath:dst_path error:&err]) {
            err = nil;
            if (![fm copyItemAtPath:[compiled_tmp path] toPath:dst_path error:&err]) {
                NSLog(@"[libane_eagle] copyItemAtPath error: %@", err);
                return -3;
            }
            [fm removeItemAtURL:compiled_tmp error:nil];
        }
        return 0;
    }
}

}  // extern "C"
