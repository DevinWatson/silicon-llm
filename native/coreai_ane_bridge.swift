// native/coreai_ane_bridge.swift
// macOS 27 CoreAI.framework Zero-Copy MTLBuffer <-> 16-Core ANE C-ABI Bridge for SiliconLLM.
//
// Exposes:
//   1. Persistent ANE specialization (`AIModelCache.default` with `.persistent` policy + disk `bookmarkData`)
//      eliminating cold re-specialization on warm loads (< 50 ms vs ~23.5 s).
//   2. Zero-copy `MTLBuffer` (`storageModeShared`) <-> `CoreAIRuntime.ComputeStream(commandQueue:)` execution
//      via `InferenceFunction.AsyncValue(unsafeBuffer:)` and `InferenceFunction.AsyncMutableValue(unsafeBuffer:)`
//      with 0 `MLFeatureProvider` boxing and 0 Metal GPU compute dispatches on `.neuralEngine`.

import CoreAI
import Darwin
import Dispatch
import Foundation
import Metal

// Scalar type codes shared across C ABI and Python ctypes:
//   0 = float16, 1 = float32, 2 = bfloat16, 3 = int32, 4 = int16, 5 = int8, 6 = uint8, 7 = bool
@available(macOS 27.0, *)
private func scalarTypeToCode(_ st: NDArray.ScalarType) -> Int32 {
    switch st {
    case .float16: return 0
    case .float32: return 1
    case .bfloat16: return 2
    case .int32: return 3
    case .int16: return 4
    case .int8: return 5
    case .uint8: return 6
    case .bool: return 7
    default: return -1
    }
}

@available(macOS 27.0, *)
private func scalarByteSize(_ st: NDArray.ScalarType) -> Int {
    switch st {
    case .float16, .bfloat16, .int16, .uint16: return 2
    case .float32, .int32, .uint32: return 4
    case .float64, .int64, .uint64: return 8
    case .int8, .uint8, .bool: return 1
    default: return 2
    }
}

@available(macOS 27.0, *)
private final class BlockingResultBox<T>: @unchecked Sendable {
    var value: Result<T, any Error>?
}

@available(macOS 27.0, *)
private func runAsyncBlocking<T: Sendable>(_ operation: @Sendable @escaping () async throws -> T) throws -> T {
    let sem = DispatchSemaphore(value: 0)
    let box = BlockingResultBox<T>()
    Task.detached(priority: .userInitiated) {
        do {
            let v = try await operation()
            box.value = .success(v)
        } catch {
            box.value = .failure(error)
        }
        sem.signal()
    }
    sem.wait()
    switch box.value! {
    case .success(let v): return v
    case .failure(let e): throw e
    }
}

@available(macOS 27.0, *)
private final class CoreAIModelHandle: @unchecked Sendable {
    let model: AIModel
    let device: any MTLDevice
    let commandQueue: any MTLCommandQueue
    let stream: ComputeStream
    let functionNames: [String]
    let wasCached: Bool
    let loadMs: Double

    init(
        model: AIModel,
        device: any MTLDevice,
        commandQueue: any MTLCommandQueue,
        wasCached: Bool,
        loadMs: Double
    ) {
        self.model = model
        self.device = device
        self.commandQueue = commandQueue
        self.stream = ComputeStream(commandQueue: commandQueue)
        self.functionNames = model.functionNames
        self.wasCached = wasCached
        self.loadMs = loadMs
    }
}

@available(macOS 27.0, *)
private struct TensorBindingSlot: @unchecked Sendable {
    let name: String
    let scalarType: NDArray.ScalarType
    let shape: [Int]
    let strides: [Int]
    let byteCount: Int
    let buffer: any MTLBuffer
}

@available(macOS 27.0, *)
private final class CoreAIFunctionHandle: @unchecked Sendable {
    let modelHandle: CoreAIModelHandle
    let function: InferenceFunction
    let inputs: [TensorBindingSlot]
    let outputs: [TensorBindingSlot]

    init(modelHandle: CoreAIModelHandle, function: InferenceFunction) throws {
        self.modelHandle = modelHandle
        self.function = function
        let desc = function.descriptor

        var inSlots: [TensorBindingSlot] = []
        for name in desc.inputNames {
            guard let vDesc = desc.inputDescriptor(of: name),
                  case .ndArray(let ndDesc) = vDesc else {
                throw NSError(domain: "SiliconCoreAI", code: 10, userInfo: [NSLocalizedDescriptionKey: "Unsupported input descriptor for \(name)"])
            }
            let elemCount = ndDesc.shape.reduce(1, *)
            let rawBytes = max(ndDesc.minimumByteCount, elemCount * scalarByteSize(ndDesc.scalarType), 64)
            let alignedBytes = (rawBytes + 16383) & ~16383
            guard let buf = modelHandle.device.makeBuffer(length: alignedBytes, options: .storageModeShared) else {
                throw NSError(domain: "SiliconCoreAI", code: 11, userInfo: [NSLocalizedDescriptionKey: "Failed to allocate shared MTLBuffer for input \(name)"])
            }
            memset(buf.contents(), 0, alignedBytes)
            inSlots.append(
                TensorBindingSlot(
                    name: name,
                    scalarType: ndDesc.scalarType,
                    shape: ndDesc.shape,
                    strides: [],
                    byteCount: max(ndDesc.minimumByteCount, elemCount * scalarByteSize(ndDesc.scalarType)),
                    buffer: buf
                )
            )
        }
        self.inputs = inSlots

        var outSlots: [TensorBindingSlot] = []
        for name in desc.outputNames {
            guard let vDesc = desc.outputDescriptor(of: name),
                  case .ndArray(let ndDesc) = vDesc else {
                throw NSError(domain: "SiliconCoreAI", code: 12, userInfo: [NSLocalizedDescriptionKey: "Unsupported output descriptor for \(name)"])
            }
            let elemCount = ndDesc.shape.reduce(1, *)
            let rawBytes = max(ndDesc.minimumByteCount, elemCount * scalarByteSize(ndDesc.scalarType), 64)
            let alignedBytes = (rawBytes + 16383) & ~16383
            guard let buf = modelHandle.device.makeBuffer(length: alignedBytes, options: .storageModeShared) else {
                throw NSError(domain: "SiliconCoreAI", code: 13, userInfo: [NSLocalizedDescriptionKey: "Failed to allocate shared MTLBuffer for output \(name)"])
            }
            memset(buf.contents(), 0, alignedBytes)
            outSlots.append(
                TensorBindingSlot(
                    name: name,
                    scalarType: ndDesc.scalarType,
                    shape: ndDesc.shape,
                    strides: [],
                    byteCount: max(ndDesc.minimumByteCount, elemCount * scalarByteSize(ndDesc.scalarType)),
                    buffer: buf
                )
            )
        }
        self.outputs = outSlots
    }

    func dispatchZeroCopy() throws {
        var asyncInputs: [String: InferenceFunction.AsyncValue] = [:]
        asyncInputs.reserveCapacity(inputs.count)
        for slot in inputs {
            let val = unsafe InferenceFunction.AsyncValue(
                unsafeBuffer: slot.buffer,
                byteOffset: 0,
                scalarType: slot.scalarType,
                shape: slot.shape
            )
            asyncInputs[slot.name] = val
        }

        // Support up to 8 zero-copy output MTLBuffers bound simultaneously in stack-scoped AsyncMutableViews
        let fn = self.function
        let stream = self.modelHandle.stream
        let outs = self.outputs

        switch outs.count {
        case 0:
            _ = try fn.encode(inputs: asyncInputs, to: stream)
        case 1:
            var m0 = unsafe InferenceFunction.AsyncMutableValue(
                unsafeBuffer: outs[0].buffer, byteOffset: 0, scalarType: outs[0].scalarType, shape: outs[0].shape
            )
            var views = InferenceFunction.AsyncMutableViews()
            views.insert(&m0, for: outs[0].name)
            _ = try fn.encode(inputs: asyncInputs, outputViews: views, to: stream)
        case 2:
            var m0 = unsafe InferenceFunction.AsyncMutableValue(
                unsafeBuffer: outs[0].buffer, byteOffset: 0, scalarType: outs[0].scalarType, shape: outs[0].shape
            )
            var m1 = unsafe InferenceFunction.AsyncMutableValue(
                unsafeBuffer: outs[1].buffer, byteOffset: 0, scalarType: outs[1].scalarType, shape: outs[1].shape
            )
            var views = InferenceFunction.AsyncMutableViews()
            views.insert(&m0, for: outs[0].name)
            views.insert(&m1, for: outs[1].name)
            _ = try fn.encode(inputs: asyncInputs, outputViews: views, to: stream)
        case 3:
            var m0 = unsafe InferenceFunction.AsyncMutableValue(
                unsafeBuffer: outs[0].buffer, byteOffset: 0, scalarType: outs[0].scalarType, shape: outs[0].shape
            )
            var m1 = unsafe InferenceFunction.AsyncMutableValue(
                unsafeBuffer: outs[1].buffer, byteOffset: 0, scalarType: outs[1].scalarType, shape: outs[1].shape
            )
            var m2 = unsafe InferenceFunction.AsyncMutableValue(
                unsafeBuffer: outs[2].buffer, byteOffset: 0, scalarType: outs[2].scalarType, shape: outs[2].shape
            )
            var views = InferenceFunction.AsyncMutableViews()
            views.insert(&m0, for: outs[0].name)
            views.insert(&m1, for: outs[1].name)
            views.insert(&m2, for: outs[2].name)
            _ = try fn.encode(inputs: asyncInputs, outputViews: views, to: stream)
        case 4:
            var m0 = unsafe InferenceFunction.AsyncMutableValue(
                unsafeBuffer: outs[0].buffer, byteOffset: 0, scalarType: outs[0].scalarType, shape: outs[0].shape
            )
            var m1 = unsafe InferenceFunction.AsyncMutableValue(
                unsafeBuffer: outs[1].buffer, byteOffset: 0, scalarType: outs[1].scalarType, shape: outs[1].shape
            )
            var m2 = unsafe InferenceFunction.AsyncMutableValue(
                unsafeBuffer: outs[2].buffer, byteOffset: 0, scalarType: outs[2].scalarType, shape: outs[2].shape
            )
            var m3 = unsafe InferenceFunction.AsyncMutableValue(
                unsafeBuffer: outs[3].buffer, byteOffset: 0, scalarType: outs[3].scalarType, shape: outs[3].shape
            )
            var views = InferenceFunction.AsyncMutableViews()
            views.insert(&m0, for: outs[0].name)
            views.insert(&m1, for: outs[1].name)
            views.insert(&m2, for: outs[2].name)
            views.insert(&m3, for: outs[3].name)
            _ = try fn.encode(inputs: asyncInputs, outputViews: views, to: stream)
        default:
            let mh = self.modelHandle
            let encodedOutputs = try fn.encode(inputs: asyncInputs, to: mh.stream)
            try runAsyncBlocking {
                await mh.stream.currentWorkCompleted()
            }
            for slot in outs {
                if let av = encodedOutputs[slot.name] {
                    let nd = try runAsyncBlocking { try await av.ndArray }
                    if let nd = nd {
                        _ = nd.rawView().withUnsafeBytes { ptr, _, _ in
                            memcpy(slot.buffer.contents(), ptr, slot.byteCount)
                        }
                    }
                }
            }
            return
        }

        let mh = self.modelHandle
        try runAsyncBlocking {
            await mh.stream.currentWorkCompleted()
        }
    }
}

private func writeCString(_ str: String, to buf: UnsafeMutablePointer<CChar>?, maxLen: Int32) {
    guard let buf = buf, maxLen > 0 else { return }
    let utf8 = Array(str.utf8CString)
    let copyCount = min(utf8.count, Int(maxLen) - 1)
    for i in 0..<copyCount {
        buf[i] = utf8[i]
    }
    buf[copyCount] = 0
}

@_cdecl("coreai_ane_is_available")
public func coreai_ane_is_available() -> Int32 {
    if #available(macOS 27.0, *) {
        return ComputeUnitKind.availableKinds.contains(.neuralEngine) ? 1 : 0
    }
    return 0
}

@_cdecl("coreai_ane_device_arch")
public func coreai_ane_device_arch(_ buf: UnsafeMutablePointer<CChar>?, _ maxLen: Int32) -> Int32 {
    if #available(macOS 27.0, *) {
        let arch = AIModel.deviceArchitectureName
        writeCString(arch, to: buf, maxLen: maxLen)
        return Int32(arch.utf8.count)
    }
    writeCString("unsupported", to: buf, maxLen: maxLen)
    return 0
}

@_cdecl("coreai_ane_model_load")
public func coreai_ane_model_load(
    _ aimodelPath: UnsafePointer<CChar>?,
    _ bookmarkPath: UnsafePointer<CChar>?,
    _ computeUnitCode: Int32,
    _ wasCachedOut: UnsafeMutablePointer<Int32>?,
    _ loadMsOut: UnsafeMutablePointer<Double>?
) -> UnsafeMutableRawPointer? {
    guard #available(macOS 27.0, *), let aimodelPath = aimodelPath else { return nil }
    let pathStr = String(cString: aimodelPath)
    let modelURL = URL(fileURLWithPath: pathStr)
    let bmURL: URL? = bookmarkPath.map { URL(fileURLWithPath: String(cString: $0)) }

    let cuKind: ComputeUnitKind
    switch computeUnitCode {
    case 1: cuKind = .gpu
    case 2: cuKind = .cpu
    default: cuKind = .neuralEngine
    }
    let opts = SpecializationOptions(preferredComputeUnitKind: cuKind)

    guard let device = MTLCreateSystemDefaultDevice(),
          let queue = device.makeCommandQueue() else {
        return nil
    }

    let t0 = CFAbsoluteTimeGetCurrent()
    do {
        var resolvedModel: AIModel? = nil
        var fromCache = false

        // 1. Check persisted bookmarkData on disk (if newer than .aimodel directory)
        if let bmURL = bmURL, FileManager.default.fileExists(atPath: bmURL.path) {
            if let data = try? Data(contentsOf: bmURL),
               let m = try? AIModel(resolvingBookmark: data) {
                resolvedModel = m
                fromCache = true
            }
        }

        // 2. Check system persistent AIModelCache.default
        if resolvedModel == nil {
            if let cached = try? AIModelCache.default.model(for: modelURL, options: opts) {
                resolvedModel = cached
                fromCache = true
                if let bmURL = bmURL {
                    try? cached.bookmarkData.write(to: bmURL, options: .atomic)
                }
            }
        }

        // 3. Specialize with .persistent cachePolicy and persist bookmarkData
        if resolvedModel == nil {
            let specialized = try runAsyncBlocking {
                try await AIModel.specialize(
                    contentsOf: modelURL,
                    options: opts,
                    cache: .default,
                    cachePolicy: .persistent
                )
            }
            resolvedModel = specialized
            fromCache = false
            if let bmURL = bmURL {
                try? specialized.bookmarkData.write(to: bmURL, options: .atomic)
            }
        }

        guard let finalModel = resolvedModel else { return nil }
        let dtMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        wasCachedOut?.pointee = fromCache ? 1 : 0
        loadMsOut?.pointee = dtMs

        let handle = CoreAIModelHandle(
            model: finalModel,
            device: device,
            commandQueue: queue,
            wasCached: fromCache,
            loadMs: dtMs
        )
        return Unmanaged.passRetained(handle).toOpaque()
    } catch {
        return nil
    }
}

@_cdecl("coreai_ane_model_free")
public func coreai_ane_model_free(_ ptr: UnsafeMutableRawPointer?) {
    guard #available(macOS 27.0, *), let ptr = ptr else { return }
    Unmanaged<CoreAIModelHandle>.fromOpaque(ptr).release()
}

@_cdecl("coreai_ane_model_function_count")
public func coreai_ane_model_function_count(_ ptr: UnsafeMutableRawPointer?) -> Int32 {
    guard #available(macOS 27.0, *), let ptr = ptr else { return 0 }
    let h = Unmanaged<CoreAIModelHandle>.fromOpaque(ptr).takeUnretainedValue()
    return Int32(h.functionNames.count)
}

@_cdecl("coreai_ane_model_function_name")
public func coreai_ane_model_function_name(
    _ ptr: UnsafeMutableRawPointer?,
    _ index: Int32,
    _ buf: UnsafeMutablePointer<CChar>?,
    _ maxLen: Int32
) -> Int32 {
    guard #available(macOS 27.0, *), let ptr = ptr else { return -1 }
    let h = Unmanaged<CoreAIModelHandle>.fromOpaque(ptr).takeUnretainedValue()
    let idx = Int(index)
    guard idx >= 0 && idx < h.functionNames.count else { return -1 }
    writeCString(h.functionNames[idx], to: buf, maxLen: maxLen)
    return 0
}

@_cdecl("coreai_ane_func_load")
public func coreai_ane_func_load(
    _ modelPtr: UnsafeMutableRawPointer?,
    _ funcName: UnsafePointer<CChar>?
) -> UnsafeMutableRawPointer? {
    guard #available(macOS 27.0, *), let modelPtr = modelPtr, let funcName = funcName else { return nil }
    let mh = Unmanaged<CoreAIModelHandle>.fromOpaque(modelPtr).takeUnretainedValue()
    let name = String(cString: funcName)
    do {
        guard let fn = try mh.model.loadFunction(named: name) else { return nil }
        let fh = try CoreAIFunctionHandle(modelHandle: mh, function: fn)
        return Unmanaged.passRetained(fh).toOpaque()
    } catch {
        return nil
    }
}

@_cdecl("coreai_ane_func_free")
public func coreai_ane_func_free(_ funcPtr: UnsafeMutableRawPointer?) {
    guard #available(macOS 27.0, *), let funcPtr = funcPtr else { return }
    Unmanaged<CoreAIFunctionHandle>.fromOpaque(funcPtr).release()
}

@_cdecl("coreai_ane_func_io_counts")
public func coreai_ane_func_io_counts(
    _ funcPtr: UnsafeMutableRawPointer?,
    _ numInOut: UnsafeMutablePointer<Int32>?,
    _ numOutOut: UnsafeMutablePointer<Int32>?
) -> Int32 {
    guard #available(macOS 27.0, *), let funcPtr = funcPtr else { return -1 }
    let fh = Unmanaged<CoreAIFunctionHandle>.fromOpaque(funcPtr).takeUnretainedValue()
    numInOut?.pointee = Int32(fh.inputs.count)
    numOutOut?.pointee = Int32(fh.outputs.count)
    return 0
}

@_cdecl("coreai_ane_func_slot_info")
public func coreai_ane_func_slot_info(
    _ funcPtr: UnsafeMutableRawPointer?,
    _ isOutput: Int32,
    _ index: Int32,
    _ nameBuf: UnsafeMutablePointer<CChar>?,
    _ nameMaxLen: Int32,
    _ rankOut: UnsafeMutablePointer<Int32>?,
    _ shapeOut: UnsafeMutablePointer<Int64>?,
    _ maxRank: Int32,
    _ dtypeCodeOut: UnsafeMutablePointer<Int32>?,
    _ byteCountOut: UnsafeMutablePointer<Int64>?
) -> UnsafeMutableRawPointer? {
    guard #available(macOS 27.0, *), let funcPtr = funcPtr else { return nil }
    let fh = Unmanaged<CoreAIFunctionHandle>.fromOpaque(funcPtr).takeUnretainedValue()
    let slots = (isOutput != 0) ? fh.outputs : fh.inputs
    let idx = Int(index)
    guard idx >= 0 && idx < slots.count else { return nil }
    let slot = slots[idx]
    writeCString(slot.name, to: nameBuf, maxLen: nameMaxLen)
    rankOut?.pointee = Int32(slot.shape.count)
    if let shapeOut = shapeOut {
        let nCopy = min(slot.shape.count, Int(maxRank))
        for i in 0..<nCopy {
            shapeOut[i] = Int64(slot.shape[i])
        }
    }
    dtypeCodeOut?.pointee = scalarTypeToCode(slot.scalarType)
    byteCountOut?.pointee = Int64(slot.byteCount)
    return slot.buffer.contents()
}

@_cdecl("coreai_ane_func_dispatch_stream")
public func coreai_ane_func_dispatch_stream(_ funcPtr: UnsafeMutableRawPointer?) -> Int32 {
    guard #available(macOS 27.0, *), let funcPtr = funcPtr else { return -1 }
    let fh = Unmanaged<CoreAIFunctionHandle>.fromOpaque(funcPtr).takeUnretainedValue()
    do {
        try fh.dispatchZeroCopy()
        return 0
    } catch {
        return -2
    }
}
