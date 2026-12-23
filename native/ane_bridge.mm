// Native Objective-C++ Core ML 16-Core Apple Neural Engine (ANE) Bridge (`libane_eagle.dylib`)
// Executes compiled `.mlmodelc` neural draft heads and Eco-gear Core ML stages directly on
// `<MLNeuralEngineComputeDevice>` (`MLComputeUnitsCPUAndNeuralEngine`).
//
// APIs (100% backwards-compatible with v4 + v5 Zero-Copy IOSurface & Eco-Gear extensions):
//   - Legacy synchronous single-output ABI (unchanged):
//       ane_model_load / ane_model_predict_fp16 / ane_model_free
//   - EAGLE ABI (unchanged):
//       ane_eagle_load / ane_eagle_step_fp16 (S=1) / ane_eagle_step_batch_fp16 (S>1) / ane_eagle_free
//   - Non-blocking async GCD ABI (unchanged):
//       ane_eagle_submit_async / ane_eagle_poll_async / ane_eagle_wait_async / ane_eagle_total_ane_ms
//   - v5 Zero-Copy IOSurface + Metal Shared UMA ABI:
//       ane_eagle_create_iosurface_buf / ane_eagle_iosurface_ptr / ane_eagle_iosurface_stride /
//       ane_eagle_iosurface_bytes_per_row / ane_eagle_iosurface_mtl_buffer /
//       ane_eagle_iosurface_verify_zero_copy / ane_eagle_step_iosurface /
//       ane_eagle_submit_iosurface_async / ane_eagle_free_iosurface_buf
//   - v5 Eco-Gear Multi-Function Core ML ABI (0 Metal dispatches on CPUAndNeuralEngine):
//       ane_model_load_function / ane_model_predict_int32_to_fp16 / ane_model_query_io_count
//
// Tensor layout everywhere: channel-major FP16 [C, S] (Core ML NeuralNetwork [C, 1, S] blobs).
// Input name "x", outputs "y" (hidden / primary) and optional "z" (secondary, e.g. draft-vocab logits).

#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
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
    long long n_zero_copy_predicts = 0;
    std::chrono::steady_clock::time_point submit_t{};
};

struct ANEIOSurfaceBuf {
    IOSurfaceRef surface = nullptr;
    CVPixelBufferRef pixel_buffer = nullptr;
    MLMultiArray* multi_array = nil;
    MLFeatureValue* feature_value = nil;
    id<MTLBuffer> mtl_buffer = nil;
    void* base_ptr = nullptr;
    int c_dim = 0;
    int s_dim = 0;
    int stride_c = 0;          // Row stride in FP16 elements (bytes_per_row / 2)
    size_t bytes_per_row = 0;  // 64-byte aligned for ANE DMA engine
    size_t alloc_size = 0;     // 16384-byte page aligned for Metal newBufferWithBytesNoCopy
};

namespace {

inline double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

id<MTLDevice> shared_metal_device() {
    static id<MTLDevice> dev = nil;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        dev = MTLCreateSystemDefaultDevice();
    });
    return dev;
}

inline size_t align_up(size_t v, size_t alignment) {
    return (v + alignment - 1) & ~(alignment - 1);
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

int copy_out_to_iosurface(MLMultiArray* arr, ANEIOSurfaceBuf* dst_buf) {
    if (!arr || !dst_buf) return -5;
    // Fast-path: Core ML wrote directly into dst_buf via outputBackings -> 0 bytes copied!
    if (arr == dst_buf->multi_array ||
        (arr.pixelBuffer != nullptr && arr.pixelBuffer == dst_buf->pixel_buffer) ||
        arr.dataPointer == dst_buf->base_ptr) {
        return 0;
    }
    const int c_out = dst_buf->c_dim;
    const int s_out = dst_buf->s_dim;
    const int64_t src_stride_c = [arr.strides[0] longLongValue];
    const int64_t dst_stride_c = dst_buf->stride_c;
    IOSurfaceLock(dst_buf->surface, 0, nullptr);
    uint16_t* dst = reinterpret_cast<uint16_t*>(IOSurfaceGetBaseAddress(dst_buf->surface));
    int rc = 0;
    if (arr.dataType == MLMultiArrayDataTypeFloat16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(arr.dataPointer);
        if (src_stride_c == dst_stride_c && dst_stride_c == s_out) {
            std::memcpy(dst, src, static_cast<size_t>(c_out) * s_out * sizeof(uint16_t));
        } else {
            for (int c = 0; c < c_out; ++c) {
                std::memcpy(dst + c * dst_stride_c, src + c * src_stride_c, static_cast<size_t>(s_out) * sizeof(uint16_t));
            }
        }
    } else if (arr.dataType == MLMultiArrayDataTypeFloat32) {
        const float* src = reinterpret_cast<const float*>(arr.dataPointer);
        __fp16* d = reinterpret_cast<__fp16*>(dst);
        for (int c = 0; c < c_out; ++c) {
            for (int s = 0; s < s_out; ++s) {
                d[c * dst_stride_c + s] = static_cast<__fp16>(src[c * src_stride_c + s]);
            }
        }
    } else {
        rc = -6;
    }
    IOSurfaceUnlock(dst_buf->surface, 0, nullptr);
    return rc;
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

// Zero-copy IOSurface prediction: input MLMultiArray backed by IOSurface -> ANE DMA -> outputBackings IOSurface.
int run_predict_iosurface(ANEHandle* h, ANEIOSurfaceBuf* in_buf, ANEIOSurfaceBuf* out_y_buf, ANEIOSurfaceBuf* out_z_buf) {
    @autoreleasepool {
        if (!h || !in_buf || (!out_y_buf && !out_z_buf)) return -1;
        auto t0 = std::chrono::steady_clock::now();
        NSError* err = nil;
        MLDictionaryFeatureProvider* provider = [[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{@"x" : in_buf->feature_value}
                         error:&err];
        if (!provider || err) {
            NSLog(@"[libane_eagle] IOSurface provider error: %@", err);
            return -3;
        }

        MLPredictionOptions* opts = [[MLPredictionOptions alloc] init];
        NSMutableDictionary<NSString*, id>* backings = [NSMutableDictionary dictionaryWithCapacity:2];
        if (out_y_buf && out_y_buf->multi_array) {
            backings[@"y"] = out_y_buf->multi_array;
        }
        if (out_z_buf && out_z_buf->multi_array) {
            backings[@"z"] = out_z_buf->multi_array;
        }
        opts.outputBackings = backings;

        id<MLFeatureProvider> res = [h->model predictionFromFeatures:provider options:opts error:&err];
        bool used_zero_copy_backing = (res != nil && err == nil);
        if (!used_zero_copy_backing) {
            // Fallback cleanly if model's compiled output dtype/shape refuses CVPixelBuffer outputBacking
            err = nil;
            MLPredictionOptions* plain_opts = [[MLPredictionOptions alloc] init];
            res = [h->model predictionFromFeatures:provider options:plain_opts error:&err];
            if (!res || err) {
                NSLog(@"[libane_eagle] IOSurface prediction error: %@", err);
                return -4;
            }
        }

        int rc = 0;
        if (out_y_buf) {
            MLMultiArray* y_arr = [res featureValueForName:@"y"].multiArrayValue;
            rc = copy_out_to_iosurface(y_arr, out_y_buf);
        }
        if (rc == 0 && out_z_buf) {
            MLMultiArray* z_arr = [res featureValueForName:@"z"].multiArrayValue;
            rc = copy_out_to_iosurface(z_arr, out_z_buf);
        }
        h->last_ane_ms = ms_since(t0);
        h->total_ane_ms += h->last_ane_ms;
        h->n_predicts += 1;
        if (used_zero_copy_backing) {
            h->n_zero_copy_predicts += 1;
        }
        return rc;
    }
}

}  // namespace

extern "C" {

// compute_units: 0 = all, 1 = cpuAndNeuralEngine (force ANE, never touch GPU!), 2 = cpuOnly
void* ane_model_load_function(const char* mlmodelc_path, const char* func_name, int compute_units) {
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
        if (func_name && func_name[0] != '\0') {
            if (@available(macOS 15.0, *)) {
                cfg.functionName = [NSString stringWithUTF8String:func_name];
            }
        }
        NSError* err = nil;
        MLModel* m = [MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
        if (!m || err) {
            NSLog(@"[libane_eagle] Failed to load %@ (fn=%s): %@", pathStr, func_name ? func_name : "", err);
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

void* ane_model_load(const char* mlmodelc_path, int compute_units) {
    return ane_model_load_function(mlmodelc_path, nullptr, compute_units);
}

int ane_model_query_io_count(void* handle, int* out_num_inputs, int* out_num_outputs) {
    @autoreleasepool {
        if (!handle) return -1;
        auto* h = reinterpret_cast<ANEHandle*>(handle);
        MLModelDescription* desc = h->model.modelDescription;
        if (out_num_inputs) *out_num_inputs = static_cast<int>(desc.inputDescriptionsByName.count);
        if (out_num_outputs) *out_num_outputs = static_cast<int>(desc.outputDescriptionsByName.count);
        return 0;
    }
}

int ane_model_predict_int32_to_fp16(
    void* handle,
    const char* in_name,
    const int32_t* in_ids,
    int batch_dim,
    int seq_dim,
    const char* out_name,
    uint16_t* out_fp16,
    int out_elems
) {
    @autoreleasepool {
        if (!handle || !in_name || !in_ids || !out_name || !out_fp16) return -1;
        auto* h = reinterpret_cast<ANEHandle*>(handle);
        NSError* err = nil;
        NSArray<NSNumber*>* shape = (batch_dim > 0) ? @[@(batch_dim), @(seq_dim)] : @[@(seq_dim)];
        MLMultiArray* in_arr = [[MLMultiArray alloc] initWithShape:shape dataType:MLMultiArrayDataTypeInt32 error:&err];
        if (!in_arr || err) return -2;
        const int n_in = (batch_dim > 0 ? batch_dim : 1) * seq_dim;
        std::memcpy(in_arr.dataPointer, in_ids, static_cast<size_t>(n_in) * sizeof(int32_t));
        NSString* ik = [NSString stringWithUTF8String:in_name];
        NSString* ok = [NSString stringWithUTF8String:out_name];
        MLDictionaryFeatureProvider* provider = [[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{ik : [MLFeatureValue featureValueWithMultiArray:in_arr]}
                         error:&err];
        if (!provider || err) return -3;
        auto t0 = std::chrono::steady_clock::now();
        id<MLFeatureProvider> res = [h->model predictionFromFeatures:provider error:&err];
        if (!res || err) {
            NSLog(@"[libane_eagle] int32 predict error: %@", err);
            return -4;
        }
        MLMultiArray* out_arr = [res featureValueForName:ok].multiArrayValue;
        if (!out_arr) return -5;
        const int avail = static_cast<int>(out_arr.count);
        const int n_copy = (out_elems < avail) ? out_elems : avail;
        if (out_arr.dataType == MLMultiArrayDataTypeFloat16) {
            std::memcpy(out_fp16, out_arr.dataPointer, static_cast<size_t>(n_copy) * sizeof(uint16_t));
        } else if (out_arr.dataType == MLMultiArrayDataTypeFloat32) {
            const float* src = reinterpret_cast<const float*>(out_arr.dataPointer);
            __fp16* dst = reinterpret_cast<__fp16*>(out_fp16);
            for (int i = 0; i < n_copy; ++i) dst[i] = static_cast<__fp16>(src[i]);
        } else {
            return -6;
        }
        h->last_ane_ms = ms_since(t0);
        h->total_ane_ms += h->last_ane_ms;
        h->n_predicts += 1;
        return 0;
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

long long ane_eagle_zero_copy_count(void* handle) {
    if (!handle) return 0;
    return reinterpret_cast<ANEHandle*>(handle)->n_zero_copy_predicts;
}

// ---------------------------------------------------------------------------------------------
// v5 Zero-Copy IOSurface + Metal Shared UMA ABI (0 memcpy between Metal 4 GPU and 16-Core ANE!)
//
// Allocates a single page-aligned IOSurface (pixel format 'L00h' = OneComponent16Half),
// wraps it directly into:
//   1. CVPixelBufferRef -> MLMultiArray(initWithPixelBuffer:shape:@[C, 1, S]) for ANE DMA
//   2. id<MTLBuffer> via [MTLDevice newBufferWithBytesNoCopy:IOSurfaceGetBaseAddress(...)] for GPU
//   3. Direct UMA host pointer returned by ane_eagle_iosurface_ptr()
// All three share the EXACT SAME physical/virtual Unified Memory address!
// ---------------------------------------------------------------------------------------------
void* ane_eagle_create_iosurface_buf(int c_dim, int s_dim) {
    @autoreleasepool {
        if (c_dim <= 0 || s_dim <= 0) return nullptr;
        const size_t bpe = sizeof(uint16_t);
        const size_t bytes_per_row = align_up(static_cast<size_t>(s_dim) * bpe, 64);
        const size_t raw_size = static_cast<size_t>(c_dim) * bytes_per_row;
        const size_t page_size = 16384;  // Apple Silicon arm64 page granularity
        const size_t alloc_size = align_up(raw_size, page_size);

        NSDictionary* props = @{
            (id)kIOSurfaceWidth : @(s_dim),
            (id)kIOSurfaceHeight : @(c_dim),
            (id)kIOSurfaceBytesPerElement : @(bpe),
            (id)kIOSurfaceBytesPerRow : @(bytes_per_row),
            (id)kIOSurfaceAllocSize : @(alloc_size),
            (id)kIOSurfacePixelFormat : @(kCVPixelFormatType_OneComponent16Half),
        };
        IOSurfaceRef surface = IOSurfaceCreate((__bridge CFDictionaryRef)props);
        if (!surface) {
            NSLog(@"[libane_eagle] IOSurfaceCreate failed for [%d, 1, %d]", c_dim, s_dim);
            return nullptr;
        }

        CVPixelBufferRef pb = nullptr;
        CVReturn cvrc = CVPixelBufferCreateWithIOSurface(kCFAllocatorDefault, surface, nullptr, &pb);
        if (cvrc != kCVReturnSuccess || !pb) {
            NSLog(@"[libane_eagle] CVPixelBufferCreateWithIOSurface failed: %d", cvrc);
            CFRelease(surface);
            return nullptr;
        }

        NSArray<NSNumber*>* shape = @[@(c_dim), @(1), @(s_dim)];
        MLMultiArray* arr = [[MLMultiArray alloc] initWithPixelBuffer:pb shape:shape];
        if (!arr) {
            NSLog(@"[libane_eagle] MLMultiArray initWithPixelBuffer failed for [%d, 1, %d]", c_dim, s_dim);
            CVPixelBufferRelease(pb);
            CFRelease(surface);
            return nullptr;
        }

        // Probe & zero-initialize via lock/unlock so virtual address is mapped & coherent
        IOSurfaceLock(surface, 0, nullptr);
        void* base_ptr = IOSurfaceGetBaseAddress(surface);
        const size_t actual_bpr = IOSurfaceGetBytesPerRow(surface);
        const size_t actual_alloc = IOSurfaceGetAllocSize(surface);
        if (base_ptr) {
            std::memset(base_ptr, 0, actual_alloc);
        }
        IOSurfaceUnlock(surface, 0, nullptr);

        if (!base_ptr) {
            CVPixelBufferRelease(pb);
            CFRelease(surface);
            return nullptr;
        }

        // Bind exact same page-aligned IOSurface UMA pointer to Metal 4 GPU with ZERO copy!
        id<MTLDevice> dev = shared_metal_device();
        id<MTLBuffer> mtl_buf = nil;
        if (dev) {
            const size_t mtl_len = align_up(actual_alloc, page_size);
            if ((reinterpret_cast<uintptr_t>(base_ptr) % page_size) == 0 && actual_alloc >= page_size) {
                mtl_buf = [dev newBufferWithBytesNoCopy:base_ptr
                                                 length:actual_alloc
                                                options:MTLResourceStorageModeShared
                                            deallocator:nil];
            }
            if (!mtl_buf && mtl_len == actual_alloc) {
                mtl_buf = [dev newBufferWithBytesNoCopy:base_ptr
                                                 length:mtl_len
                                                options:MTLResourceStorageModeShared
                                            deallocator:nil];
            }
        }

        auto* buf = new ANEIOSurfaceBuf();
        buf->surface = surface;
        buf->pixel_buffer = pb;
        buf->multi_array = arr;
        buf->feature_value = [MLFeatureValue featureValueWithMultiArray:arr];
        buf->mtl_buffer = mtl_buf;
        buf->base_ptr = base_ptr;
        buf->c_dim = c_dim;
        buf->s_dim = s_dim;
        buf->bytes_per_row = actual_bpr;
        buf->stride_c = static_cast<int>(actual_bpr / sizeof(uint16_t));
        buf->alloc_size = actual_alloc;
        return reinterpret_cast<void*>(buf);
    }
}

void* ane_eagle_iosurface_ptr(void* buf) {
    if (!buf) return nullptr;
    return reinterpret_cast<ANEIOSurfaceBuf*>(buf)->base_ptr;
}

int ane_eagle_iosurface_stride(void* buf) {
    if (!buf) return 0;
    return reinterpret_cast<ANEIOSurfaceBuf*>(buf)->stride_c;
}

int ane_eagle_iosurface_bytes_per_row(void* buf) {
    if (!buf) return 0;
    return static_cast<int>(reinterpret_cast<ANEIOSurfaceBuf*>(buf)->bytes_per_row);
}

void* ane_eagle_iosurface_mtl_buffer(void* buf) {
    if (!buf) return nullptr;
    auto* b = reinterpret_cast<ANEIOSurfaceBuf*>(buf);
    return (__bridge void*)b->mtl_buffer;
}

// Returns 1 iff IOSurface base_ptr == MTLBuffer.contents == MLMultiArray.pixelBuffer backing (true zero-copy UMA).
int ane_eagle_iosurface_verify_zero_copy(void* buf) {
    if (!buf) return 0;
    auto* b = reinterpret_cast<ANEIOSurfaceBuf*>(buf);
    if (!b->base_ptr || !b->surface || !b->pixel_buffer || !b->multi_array) return 0;
    if (b->multi_array.pixelBuffer != b->pixel_buffer) return 0;
    if (b->mtl_buffer && [b->mtl_buffer contents] != b->base_ptr) return 0;
    return (b->mtl_buffer != nil) ? 1 : 0;
}

// Synchronous zero-copy IOSurface ANE inference: GPU writes directly into `in_buf` via shared UMA / MTLBuffer,
// ANE DMA reads `in_buf` and writes directly into `out_y_buf` (+ optional `out_z_buf`) via outputBackings.
int ane_eagle_step_iosurface(void* handle, void* in_buf, void* out_y_buf, void* out_z_buf) {
    @autoreleasepool {
        if (!handle || !in_buf || (!out_y_buf && !out_z_buf)) return -1;
        auto* h = reinterpret_cast<ANEHandle*>(handle);
        if (h->in_flight.load()) return -7;
        return run_predict_iosurface(
            h,
            reinterpret_cast<ANEIOSurfaceBuf*>(in_buf),
            reinterpret_cast<ANEIOSurfaceBuf*>(out_y_buf),
            reinterpret_cast<ANEIOSurfaceBuf*>(out_z_buf)
        );
    }
}

// Non-blocking async zero-copy IOSurface ANE inference (for Mirror-SD Layer-L/2 GPU/ANE overlap).
int ane_eagle_submit_iosurface_async(void* handle, void* in_buf, void* out_y_buf, void* out_z_buf) {
    @autoreleasepool {
        if (!handle || !in_buf || (!out_y_buf && !out_z_buf)) return -1;
        auto* h = reinterpret_cast<ANEHandle*>(handle);
        if (h->in_flight.load()) {
            dispatch_semaphore_wait(h->done, DISPATCH_TIME_FOREVER);
            h->in_flight.store(0);
        }
        auto* ib = reinterpret_cast<ANEIOSurfaceBuf*>(in_buf);
        auto* yb = reinterpret_cast<ANEIOSurfaceBuf*>(out_y_buf);
        auto* zb = reinterpret_cast<ANEIOSurfaceBuf*>(out_z_buf);
        h->in_flight.store(1);
        h->submit_t = std::chrono::steady_clock::now();
        dispatch_async(h->queue, ^{
            h->last_rc = run_predict_iosurface(h, ib, yb, zb);
            dispatch_semaphore_signal(h->done);
        });
        return 0;
    }
}

void ane_eagle_free_iosurface_buf(void* buf) {
    @autoreleasepool {
        if (!buf) return;
        auto* b = reinterpret_cast<ANEIOSurfaceBuf*>(buf);
        b->mtl_buffer = nil;
        b->feature_value = nil;
        b->multi_array = nil;
        if (b->pixel_buffer) {
            CVPixelBufferRelease(b->pixel_buffer);
            b->pixel_buffer = nullptr;
        }
        if (b->surface) {
            CFRelease(b->surface);
            b->surface = nullptr;
        }
        b->base_ptr = nullptr;
        delete b;
    }
}

// ---------------------------------------------------------------------------------------------
// v5 Eco Gear Native Zero-Copy Core ML 16-Core ANE End-to-End Decoder (`0` Metal GPU dispatches!)
//
// Runs `embeddings -> FFN_PF (prefill + infer with MLState) -> lm_head` strictly on
// `MLComputeUnitsCPUAndNeuralEngine`, pre-allocating reusable MLMultiArray buffers +
// outputBackings and running vectorized FP16 argmax directly in C++20 (zero Swift/Python overhead).
// ---------------------------------------------------------------------------------------------
int ane_eco_llama_generate(
    void* embed_h,
    void* ffn_prefill_h,
    void* ffn_infer_h,
    void* lm_head_h,
    const int32_t* prompt_ids,
    int prompt_len,
    int max_new_tokens,
    int context_length,
    int prefill_batch_size,
    int hidden_size,
    int32_t* out_tokens,
    double* out_prefill_sec,
    double* out_decode_sec,
    double* out_tok_times_sec
) {
    @autoreleasepool {
        if (!embed_h || !ffn_infer_h || !lm_head_h || !prompt_ids || !out_tokens || prompt_len <= 0 || max_new_tokens <= 0) {
            return -1;
        }
        auto* h_emb = reinterpret_cast<ANEHandle*>(embed_h);
        auto* h_pf  = reinterpret_cast<ANEHandle*>(ffn_prefill_h);
        auto* h_inf = reinterpret_cast<ANEHandle*>(ffn_infer_h);
        auto* h_lm  = reinterpret_cast<ANEHandle*>(lm_head_h);
        if (!h_emb->model || !h_inf->model || !h_lm->model) return -2;

        if (prompt_len >= context_length) prompt_len = context_length - 1;
        if (prompt_len + max_new_tokens > context_length) {
            max_new_tokens = context_length - prompt_len;
            if (max_new_tokens <= 0) return -3;
        }

        NSError* err = nil;
        MLState* state = [h_inf->model newState];
        if (!state) return -4;

        // Pre-allocate reusable 1-token MLMultiArrays & outputBackings (zero per-token allocs!)
        MLMultiArray* tok1_arr = [[MLMultiArray alloc] initWithShape:@[@1, @1]
                                                            dataType:MLMultiArrayDataTypeInt32
                                                               error:&err];
        MLMultiArray* pos1_arr = [[MLMultiArray alloc] initWithShape:@[@1]
                                                            dataType:MLMultiArrayDataTypeInt32
                                                               error:&err];
        MLMultiArray* mask1_arr = [[MLMultiArray alloc] initWithShape:@[@1, @1, @1, @(context_length)]
                                                             dataType:MLMultiArrayDataTypeFloat16
                                                                error:&err];
        MLMultiArray* hid1_arr = [[MLMultiArray alloc] initWithShape:@[@1, @1, @(hidden_size)]
                                                            dataType:MLMultiArrayDataTypeFloat16
                                                               error:&err];
        MLMultiArray* out1_arr = [[MLMultiArray alloc] initWithShape:@[@1, @1, @(hidden_size)]
                                                            dataType:MLMultiArrayDataTypeFloat16
                                                               error:&err];
        if (!tok1_arr || !pos1_arr || !mask1_arr || !hid1_arr || !out1_arr) return -5;

        // Initialize causal mask row to -inf (IEEE FP16 0xFC00)
        uint16_t* mask1_ptr = reinterpret_cast<uint16_t*>(mask1_arr.dataPointer);
        for (int c = 0; c < context_length; ++c) mask1_ptr[c] = 0xFC00;

        int32_t* tok1_ptr = reinterpret_cast<int32_t*>(tok1_arr.dataPointer);
        int32_t* pos1_ptr = reinterpret_cast<int32_t*>(pos1_arr.dataPointer);

        MLFeatureValue* fv_tok1  = [MLFeatureValue featureValueWithMultiArray:tok1_arr];
        MLFeatureValue* fv_pos1  = [MLFeatureValue featureValueWithMultiArray:pos1_arr];
        MLFeatureValue* fv_mask1 = [MLFeatureValue featureValueWithMultiArray:mask1_arr];
        MLFeatureValue* fv_hid1  = [MLFeatureValue featureValueWithMultiArray:hid1_arr];
        MLFeatureValue* fv_out1  = [MLFeatureValue featureValueWithMultiArray:out1_arr];

        // Check whether infer model expects update_mask
        NSDictionary<NSString*, MLFeatureDescription*>* inf_inputs = h_inf->model.modelDescription.inputDescriptionsByName;
        BOOL has_update_mask = (inf_inputs[@"update_mask"] != nil);
        MLMultiArray* upd_arr = nil;
        uint16_t* upd_ptr = nullptr;
        MLFeatureValue* fv_upd = nil;
        if (has_update_mask) {
            upd_arr = [[MLMultiArray alloc] initWithShape:@[@1, @1, @(context_length), @1]
                                                 dataType:MLMultiArrayDataTypeFloat16
                                                    error:&err];
            upd_ptr = reinterpret_cast<uint16_t*>(upd_arr.dataPointer);
            std::memset(upd_ptr, 0, static_cast<size_t>(context_length) * sizeof(uint16_t));
            fv_upd = [MLFeatureValue featureValueWithMultiArray:upd_arr];
        }

        // Fixed reusable feature providers & outputBackings for zero-allocation decode steps
        MLDictionaryFeatureProvider* emb1_prov = [[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{@"input_ids": fv_tok1} error:&err];
        MLPredictionOptions* emb1_opts = [[MLPredictionOptions alloc] init];
        emb1_opts.outputBackings = @{@"hidden_states": hid1_arr};

        NSMutableDictionary* inf_dict = [NSMutableDictionary dictionaryWithDictionary:@{
            @"hidden_states": fv_hid1,
            @"position_ids": fv_pos1,
            @"causal_mask": fv_mask1,
            @"current_pos": fv_pos1,
        }];
        if (has_update_mask && fv_upd) inf_dict[@"update_mask"] = fv_upd;
        MLDictionaryFeatureProvider* inf1_prov = [[MLDictionaryFeatureProvider alloc]
            initWithDictionary:inf_dict error:&err];
        MLPredictionOptions* inf1_opts = [[MLPredictionOptions alloc] init];
        inf1_opts.outputBackings = @{@"output_hidden_states": out1_arr};

        MLDictionaryFeatureProvider* lm_prov = [[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{@"hidden_states": fv_out1} error:&err];

        // Discover lm_head output keys (logits1..logits8 or output_logits) and pre-allocate outputBackings
        NSDictionary<NSString*, MLFeatureDescription*>* lm_outs = h_lm->model.modelDescription.outputDescriptionsByName;
        NSMutableArray<NSString*>* logit_keys = [NSMutableArray array];
        if (lm_outs[@"logits1"] != nil) {
            for (int k = 1; k <= 16; ++k) {
                NSString* key = [NSString stringWithFormat:@"logits%d", k];
                if (lm_outs[key] != nil) [logit_keys addObject:key];
            }
        } else if (lm_outs[@"output_logits"] != nil) {
            [logit_keys addObject:@"output_logits"];
        } else {
            for (NSString* k in [[lm_outs allKeys] sortedArrayUsingSelector:@selector(compare:)]) {
                [logit_keys addObject:k];
            }
        }

        NSMutableDictionary* lm_backings = [NSMutableDictionary dictionary];
        std::vector<const __fp16*> logit_ptrs;
        std::vector<int> logit_lens;
        for (NSString* key in logit_keys) {
            MLFeatureDescription* fd = lm_outs[key];
            NSArray<NSNumber*>* shp = fd.multiArrayConstraint.shape;
            if (shp && shp.count > 0) {
                MLMultiArray* la = [[MLMultiArray alloc] initWithShape:shp
                                                              dataType:MLMultiArrayDataTypeFloat16
                                                                 error:&err];
                if (la) {
                    lm_backings[key] = la;
                    logit_ptrs.push_back(reinterpret_cast<const __fp16*>(la.dataPointer));
                    logit_lens.push_back(static_cast<int>(la.count));
                }
            }
        }
        MLPredictionOptions* lm_opts = [[MLPredictionOptions alloc] init];
        if (lm_backings.count == logit_keys.count) {
            lm_opts.outputBackings = lm_backings;
        }

        auto t_pre0 = std::chrono::steady_clock::now();

        // 1) Prefill [0 .. prompt_len - 1] using batched `prefill` function (B=prefill_batch_size) when available.
        //    When prompt_len is an exact multiple of B (e.g. 256 = 4 * 64) and `pf_out_arr` has `[1, 1, hidden_size]`
        //    (last token's post-norm hidden state), all 256 tokens execute in 4 ANE batches with 0 single-step fallbacks!
        int pos = 0;
        const int prefill_limit = prompt_len - 1;
        bool last_tok_computed_by_pf = false;
        if (h_pf && h_pf->model && prefill_batch_size > 1 && prompt_len >= prefill_batch_size) {
            NSDictionary<NSString*, MLFeatureDescription*>* pf_inputs = h_pf->model.modelDescription.inputDescriptionsByName;
            NSDictionary<NSString*, MLFeatureDescription*>* pf_outputs = h_pf->model.modelDescription.outputDescriptionsByName;
            BOOL pf_has_upd = (pf_inputs[@"update_mask"] != nil);

            MLMultiArray* emb_b_arr = [[MLMultiArray alloc] initWithShape:@[@1, @(prefill_batch_size), @(hidden_size)]
                                                                 dataType:MLMultiArrayDataTypeFloat16
                                                                    error:&err];
            MLMultiArray* pos_b_arr = [[MLMultiArray alloc] initWithShape:@[@(prefill_batch_size)]
                                                                 dataType:MLMultiArrayDataTypeInt32
                                                                    error:&err];
            MLMultiArray* cur_b_arr = [[MLMultiArray alloc] initWithShape:@[@1]
                                                                 dataType:MLMultiArrayDataTypeInt32
                                                                    error:&err];
            MLMultiArray* msk_b_arr = [[MLMultiArray alloc] initWithShape:@[@1, @1, @(prefill_batch_size), @(context_length)]
                                                                 dataType:MLMultiArrayDataTypeFloat16
                                                                    error:&err];

            // Match exact declared output shape of `prefill` (e.g. `[1, 1, 2048]` on ANEMLL vs `[1, B, H]`)!
            MLMultiArray* pf_out_arr = nil;
            MLFeatureDescription* pf_out_fd = pf_outputs[@"output_hidden_states"];
            if (pf_out_fd && pf_out_fd.multiArrayConstraint && pf_out_fd.multiArrayConstraint.shape.count > 0) {
                pf_out_arr = [[MLMultiArray alloc] initWithShape:pf_out_fd.multiArrayConstraint.shape
                                                        dataType:MLMultiArrayDataTypeFloat16
                                                           error:&err];
            }

            MLMultiArray* pf_upd_arr = nil;
            uint16_t* pf_upd_ptr = nullptr;
            if (pf_has_upd) {
                NSArray<NSNumber*>* upd_shp = pf_inputs[@"update_mask"].multiArrayConstraint.shape;
                if (!upd_shp || upd_shp.count == 0) upd_shp = @[@1, @1, @(context_length), @(prefill_batch_size)];
                pf_upd_arr = [[MLMultiArray alloc] initWithShape:upd_shp
                                                        dataType:MLMultiArrayDataTypeFloat16
                                                           error:&err];
                if (pf_upd_arr) {
                    pf_upd_ptr = reinterpret_cast<uint16_t*>(pf_upd_arr.dataPointer);
                    std::memset(pf_upd_ptr, 0, static_cast<size_t>(pf_upd_arr.count) * sizeof(uint16_t));
                }
            }

            const int max_pf_end = (pf_out_arr != nil && static_cast<int>(pf_out_arr.count) >= hidden_size)
                ? prompt_len
                : prefill_limit;

            if (emb_b_arr && pos_b_arr && cur_b_arr && msk_b_arr) {
                uint16_t* emb_b_ptr = reinterpret_cast<uint16_t*>(emb_b_arr.dataPointer);
                int32_t* pos_b_ptr  = reinterpret_cast<int32_t*>(pos_b_arr.dataPointer);
                int32_t* cur_b_ptr  = reinterpret_cast<int32_t*>(cur_b_arr.dataPointer);
                uint16_t* msk_b_ptr = reinterpret_cast<uint16_t*>(msk_b_arr.dataPointer);
                const uint16_t* hid1_u16 = reinterpret_cast<const uint16_t*>(hid1_arr.dataPointer);

                NSMutableDictionary* pf_dict = [NSMutableDictionary dictionaryWithDictionary:@{
                    @"hidden_states": [MLFeatureValue featureValueWithMultiArray:emb_b_arr],
                    @"position_ids":  [MLFeatureValue featureValueWithMultiArray:pos_b_arr],
                    @"causal_mask":   [MLFeatureValue featureValueWithMultiArray:msk_b_arr],
                    @"current_pos":   [MLFeatureValue featureValueWithMultiArray:cur_b_arr],
                }];
                if (pf_has_upd && pf_upd_arr) {
                    pf_dict[@"update_mask"] = [MLFeatureValue featureValueWithMultiArray:pf_upd_arr];
                }
                MLDictionaryFeatureProvider* pf_prov = [[MLDictionaryFeatureProvider alloc]
                    initWithDictionary:pf_dict error:&err];
                MLPredictionOptions* pf_opts = [[MLPredictionOptions alloc] init];
                if (pf_out_arr) {
                    pf_opts.outputBackings = @{@"output_hidden_states": pf_out_arr};
                }

                while (pos + prefill_batch_size <= max_pf_end) {
                    // Fill [1, B, H] embeddings via fast 1-token LUT8 embed calls
                    for (int b = 0; b < prefill_batch_size; ++b) {
                        tok1_ptr[0] = prompt_ids[pos + b];
                        id<MLFeatureProvider> eout = [h_emb->model predictionFromFeatures:emb1_prov options:emb1_opts error:&err];
                        if (!eout || err) { err = nil; goto fallback_single_prefill; }
                        std::memcpy(emb_b_ptr + static_cast<size_t>(b) * hidden_size,
                                    hid1_u16,
                                    static_cast<size_t>(hidden_size) * sizeof(uint16_t));
                        pos_b_ptr[b] = pos + b;
                        uint16_t* row_m = msk_b_ptr + static_cast<size_t>(b) * context_length;
                        for (int c = 0; c < context_length; ++c) {
                            row_m[c] = (c <= pos + b) ? 0x0000 : 0xFC00;
                        }
                    }
                    cur_b_ptr[0] = pos;
                    id<MLFeatureProvider> pout = [h_pf->model predictionFromFeatures:pf_prov usingState:state options:pf_opts error:&err];
                    if (!pout || err) { err = nil; goto fallback_single_prefill; }
                    for (int b = 0; b < prefill_batch_size; ++b) mask1_ptr[pos + b] = 0x0000;
                    pos += prefill_batch_size;
                    if (pos == prompt_len && pf_out_arr != nil) {
                        const uint16_t* pf_src = reinterpret_cast<const uint16_t*>(pf_out_arr.dataPointer);
                        const size_t last_off = static_cast<size_t>(pf_out_arr.count) - static_cast<size_t>(hidden_size);
                        std::memcpy(out1_arr.dataPointer, pf_src + last_off, static_cast<size_t>(hidden_size) * sizeof(uint16_t));
                        last_tok_computed_by_pf = true;
                    }
                }
            }
        }

    fallback_single_prefill:
        // Finish any remaining prompt tokens [pos .. prompt_len - 2] with single-step infer
        while (pos < prefill_limit) {
            tok1_ptr[0] = prompt_ids[pos];
            id<MLFeatureProvider> eout = [h_emb->model predictionFromFeatures:emb1_prov options:emb1_opts error:&err];
            if (!eout || err) return -10;
            pos1_ptr[0] = pos;
            mask1_ptr[pos] = 0x0000;
            if (has_update_mask && upd_ptr) upd_ptr[pos] = 0x3C00;  // 1.0h
            id<MLFeatureProvider> iout = [h_inf->model predictionFromFeatures:inf1_prov usingState:state options:inf1_opts error:&err];
            if (has_update_mask && upd_ptr) upd_ptr[pos] = 0x0000;
            if (!iout || err) return -11;
            ++pos;
        }

        // Helper lambda: run 1-token embed -> FFN infer -> lm_head -> vectorized FP16 argmax
        auto step_and_argmax = [&](int32_t tok_id, int cur_pos, int32_t& out_next) -> int {
            tok1_ptr[0] = tok_id;
            id<MLFeatureProvider> eout = [h_emb->model predictionFromFeatures:emb1_prov options:emb1_opts error:&err];
            if (!eout || err) return -20;
            pos1_ptr[0] = cur_pos;
            mask1_ptr[cur_pos] = 0x0000;
            if (has_update_mask && upd_ptr) upd_ptr[cur_pos] = 0x3C00;
            id<MLFeatureProvider> iout = [h_inf->model predictionFromFeatures:inf1_prov usingState:state options:inf1_opts error:&err];
            if (has_update_mask && upd_ptr) upd_ptr[cur_pos] = 0x0000;
            if (!iout || err) return -21;
            id<MLFeatureProvider> lout = [h_lm->model predictionFromFeatures:lm_prov options:lm_opts error:&err];
            if (!lout || err) return -22;

            float best_val = -1e30f;
            int32_t best_idx = 0;
            int32_t base = 0;
            if (!logit_ptrs.empty() && lm_backings.count == logit_keys.count) {
                for (size_t k = 0; k < logit_ptrs.size(); ++k) {
                    const __fp16* p = logit_ptrs[k];
                    const int n = logit_lens[k];
                    float local_best = best_val;
                    int32_t local_idx = -1;
                    for (int i = 0; i < n; ++i) {
                        float v = static_cast<float>(p[i]);
                        if (v > local_best) {
                            local_best = v;
                            local_idx = i;
                        }
                    }
                    if (local_idx >= 0) {
                        best_val = local_best;
                        best_idx = base + local_idx;
                    }
                    base += n;
                }
            } else {
                for (NSString* key in logit_keys) {
                    MLMultiArray* la = [lout featureValueForName:key].multiArrayValue;
                    if (!la) continue;
                    const __fp16* p = reinterpret_cast<const __fp16*>(la.dataPointer);
                    const int n = static_cast<int>(la.count);
                    for (int i = 0; i < n; ++i) {
                        float v = static_cast<float>(p[i]);
                        if (v > best_val) {
                            best_val = v;
                            best_idx = base + i;
                        }
                    }
                    base += n;
                }
            }
            out_next = best_idx;
            return 0;
        };

        // Last prompt token produces first generated token (closes prefill TTFT!)
        int32_t cur_tok = 0;
        if (last_tok_computed_by_pf) {
            id<MLFeatureProvider> lout = [h_lm->model predictionFromFeatures:lm_prov options:lm_opts error:&err];
            if (!lout || err) return -22;
            float best_val = -1e30f;
            int32_t best_idx = 0;
            int32_t base = 0;
            if (!logit_ptrs.empty() && lm_backings.count == logit_keys.count) {
                for (size_t k = 0; k < logit_ptrs.size(); ++k) {
                    const __fp16* p = logit_ptrs[k];
                    const int n = logit_lens[k];
                    for (int i = 0; i < n; ++i) {
                        float v = static_cast<float>(p[i]);
                        if (v > best_val) { best_val = v; best_idx = base + i; }
                    }
                    base += n;
                }
            } else {
                for (NSString* key in logit_keys) {
                    MLMultiArray* la = [lout featureValueForName:key].multiArrayValue;
                    if (!la) continue;
                    const __fp16* p = reinterpret_cast<const __fp16*>(la.dataPointer);
                    const int n = static_cast<int>(la.count);
                    for (int i = 0; i < n; ++i) {
                        float v = static_cast<float>(p[i]);
                        if (v > best_val) { best_val = v; best_idx = base + i; }
                    }
                    base += n;
                }
            }
            cur_tok = best_idx;
        } else {
            int rc = step_and_argmax(prompt_ids[prompt_len - 1], pos, cur_tok);
            if (rc != 0) return rc;
            ++pos;
        }
        int rc = 0;

        auto t_first = std::chrono::steady_clock::now();
        out_tokens[0] = cur_tok;
        if (out_tok_times_sec) {
            out_tok_times_sec[0] = std::chrono::duration<double>(t_first - t_pre0).count();
        }
        if (out_prefill_sec) {
            *out_prefill_sec = std::chrono::duration<double>(t_first - t_pre0).count();
        }

        // 2) Steady-state zero-copy ANE decode loop (0 Metal GPU dispatches!)
        auto t_dec0 = t_first;
        for (int step = 1; step < max_new_tokens; ++step) {
            int32_t nxt = 0;
            rc = step_and_argmax(cur_tok, pos, nxt);
            if (rc != 0) return rc;
            ++pos;
            cur_tok = nxt;
            out_tokens[step] = cur_tok;
            if (out_tok_times_sec) {
                out_tok_times_sec[step] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pre0).count();
            }
        }
        auto t_dec1 = std::chrono::steady_clock::now();
        if (out_decode_sec) {
            *out_decode_sec = std::chrono::duration<double>(t_dec1 - t_dec0).count();
        }
        return 0;
    }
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
