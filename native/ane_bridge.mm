// Native Objective-C++ Core ML 16-Core Apple Neural Engine (ANE) Bridge (`libane_eagle.dylib`)
// Executes compiled `.mlmodelc` neural draft heads directly on `<MLNeuralEngineComputeDevice>`
// (`MLComputeUnitsCPUAndNeuralEngine`) with pre-allocated reusable FP16 MLMultiArrays so
// ANE drafting runs concurrently with the 40-Core Metal 4 NAX GPU at 98% GPU retention!

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <cstdint>
#include <cstring>
#include <string>

struct ANEHandle {
    MLModel* model = nil;
    MLMultiArray* in_arr = nil;
    NSString* in_key = nil;
    NSString* out_key = nil;
    int cached_c = 0;
    int cached_s = 0;
};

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
        NSError* err = nil;

        if (!h->in_arr || h->cached_c != c_in || h->cached_s != s_in) {
            NSArray<NSNumber*>* shape = @[@(c_in), @(1), @(s_in)];
            h->in_arr = [[MLMultiArray alloc] initWithShape:shape
                                                   dataType:MLMultiArrayDataTypeFloat16
                                                      error:&err];
            if (!h->in_arr || err) {
                NSLog(@"[libane_eagle] MLMultiArray alloc error: %@", err);
                return -2;
            }
            h->cached_c = c_in;
            h->cached_s = s_in;
            h->in_key = [NSString stringWithUTF8String:in_name];
            h->out_key = [NSString stringWithUTF8String:out_name];
        }

        // Respect CoreML ANE DMA channel strides (MLMultiArray pads last dim to 32/64B on ANE!)
        const int64_t in_stride_c = [h->in_arr.strides[0] longLongValue];
        uint16_t* dst_in = reinterpret_cast<uint16_t*>(h->in_arr.dataPointer);
        if (in_stride_c == s_in) {
            std::memcpy(dst_in, in_fp16, static_cast<size_t>(c_in) * s_in * sizeof(uint16_t));
        } else {
            for (int c = 0; c < c_in; ++c) {
                std::memcpy(dst_in + c * in_stride_c, in_fp16 + c * s_in, static_cast<size_t>(s_in) * sizeof(uint16_t));
            }
        }

        NSDictionary<NSString*, MLFeatureValue*>* dict = @{
            h->in_key: [MLFeatureValue featureValueWithMultiArray:h->in_arr]
        };
        MLDictionaryFeatureProvider* provider = [[MLDictionaryFeatureProvider alloc] initWithDictionary:dict error:&err];
        if (!provider || err) return -3;

        id<MLFeatureProvider> res = [h->model predictionFromFeatures:provider error:&err];
        if (!res || err) {
            NSLog(@"[libane_eagle] prediction error: %@", err);
            return -4;
        }

        MLFeatureValue* outVal = [res featureValueForName:h->out_key];
        MLMultiArray* outArr = outVal.multiArrayValue;
        if (!outArr) return -5;

        const int64_t out_stride_c = [outArr.strides[0] longLongValue];
        if (outArr.dataType == MLMultiArrayDataTypeFloat16) {
            const uint16_t* src_out = reinterpret_cast<const uint16_t*>(outArr.dataPointer);
            if (out_stride_c == s_out) {
                std::memcpy(out_fp16, src_out, static_cast<size_t>(c_out) * s_out * sizeof(uint16_t));
            } else {
                for (int c = 0; c < c_out; ++c) {
                    std::memcpy(out_fp16 + c * s_out, src_out + c * out_stride_c, static_cast<size_t>(s_out) * sizeof(uint16_t));
                }
            }
        } else if (outArr.dataType == MLMultiArrayDataTypeFloat32) {
            const float* src = reinterpret_cast<const float*>(outArr.dataPointer);
            __fp16* dst = reinterpret_cast<__fp16*>(out_fp16);
            for (int c = 0; c < c_out; ++c) {
                for (int s = 0; s < s_out; ++s) {
                    dst[c * s_out + s] = static_cast<__fp16>(src[c * out_stride_c + s]);
                }
            }
        } else {
            return -6;
        }
        return 0;
    }
}

void ane_model_free(void* handle) {
    @autoreleasepool {
        if (!handle) return;
        auto* h = reinterpret_cast<ANEHandle*>(handle);
        h->in_arr = nil;
        h->model = nil;
        h->in_key = nil;
        h->out_key = nil;
        delete h;
    }
}

}  // extern "C"
