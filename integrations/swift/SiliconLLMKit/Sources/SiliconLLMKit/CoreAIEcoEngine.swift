import CoreAI
import Foundation
@preconcurrency import Metal

/// Specialization & cache telemetry returned when loading a `.aimodel` on Apple Neural Engine via `CoreAI`.
@available(macOS 27.0, *)
public struct CoreAISpecializationReport: Sendable, Equatable {
    public let deviceArchitecture: String
    public let functionNames: [String]
    public let loadedFromPersistentCache: Bool
    public let specializationLatencyMs: Double
    public let preferredComputeUnit: String

    public init(
        deviceArchitecture: String,
        functionNames: [String],
        loadedFromPersistentCache: Bool,
        specializationLatencyMs: Double,
        preferredComputeUnit: String
    ) {
        self.deviceArchitecture = deviceArchitecture
        self.functionNames = functionNames
        self.loadedFromPersistentCache = loadedFromPersistentCache
        self.specializationLatencyMs = specializationLatencyMs
        self.preferredComputeUnit = preferredComputeUnit
    }
}

/// Zero-copy `MTLBuffer` binding descriptor for a single input or output tensor in a `CoreAI` function.
@available(macOS 27.0, *)
public struct CoreAIMetalTensorBinding: @unchecked Sendable {
    public let buffer: any MTLBuffer
    public let byteOffset: Int
    public let scalarType: NDArray.ScalarType
    public let shape: [Int]

    public init(
        buffer: any MTLBuffer,
        byteOffset: Int = 0,
        scalarType: NDArray.ScalarType = .float16,
        shape: [Int]
    ) {
        self.buffer = buffer
        self.byteOffset = byteOffset
        self.scalarType = scalarType
        self.shape = shape
    }
}

public enum CoreAIEcoEngineError: Error, LocalizedError, Sendable {
    case metalDeviceUnavailable
    case functionNotFound(String)
    case bufferAllocationFailed(Int)

    public var errorDescription: String? {
        switch self {
        case .metalDeviceUnavailable:
            return "Failed to acquire default Metal device or command queue for CoreAI ComputeStream."
        case .functionNotFound(let name):
            return "CoreAI InferenceFunction '\(name)' was not found in specialized AIModel."
        case .bufferAllocationFailed(let bytes):
            return "Failed to allocate \(bytes)-byte shared MTLBuffer for zero-copy ANE I/O."
        }
    }
}

/// Native macOS 27 `CoreAI.framework` Zero-Copy `MTLBuffer` <-> 16-Core ANE Engine for SiliconLLMKit.
@available(macOS 27.0, *)
public final class CoreAIEcoEngine: @unchecked Sendable {
    public let model: AIModel
    public let device: any MTLDevice
    public let commandQueue: any MTLCommandQueue
    private let stream: ComputeStream

    public static var isNeuralEngineAvailable: Bool {
        ComputeUnitKind.availableKinds.contains(.neuralEngine)
    }

    public static var deviceArchitectureName: String {
        AIModel.deviceArchitectureName
    }

    public init(model: AIModel, device: (any MTLDevice)? = nil) throws {
        guard let dev = device ?? MTLCreateSystemDefaultDevice(),
              let queue = dev.makeCommandQueue() else {
            throw CoreAIEcoEngineError.metalDeviceUnavailable
        }
        self.model = model
        self.device = dev
        self.commandQueue = queue
        self.stream = ComputeStream(commandQueue: queue)
    }

    /// Load a `.aimodel` bundle onto the 16-core ANE using persistent `AIModelCache` + optional disk `bookmarkData`
    /// so warm loads complete in `< 50 ms` instead of re-specializing on every launch.
    public static func loadOrSpecialize(
        contentsOf modelURL: URL,
        bookmarkURL: URL? = nil,
        preferNeuralEngine: Bool = true
    ) async throws -> (engine: CoreAIEcoEngine, report: CoreAISpecializationReport) {
        let unit: ComputeUnitKind = (preferNeuralEngine && isNeuralEngineAvailable) ? .neuralEngine : .cpu
        let unitLabel = (unit == .neuralEngine) ? "neuralEngine" : "cpu"
        let opts = SpecializationOptions(preferredComputeUnitKind: unit)
        let t0 = CFAbsoluteTimeGetCurrent()

        var resolved: AIModel? = nil
        var fromCache = false

        if let bmURL = bookmarkURL, FileManager.default.fileExists(atPath: bmURL.path) {
            if let data = try? Data(contentsOf: bmURL),
               let cachedFromBookmark = try? AIModel(resolvingBookmark: data) {
                resolved = cachedFromBookmark
                fromCache = true
            }
        }

        if resolved == nil {
            if let cached = try? AIModelCache.default.model(for: modelURL, options: opts) {
                resolved = cached
                fromCache = true
                if let bmURL = bookmarkURL {
                    try? cached.bookmarkData.write(to: bmURL, options: .atomic)
                }
            }
        }

        if resolved == nil {
            let specialized = try await AIModel.specialize(
                contentsOf: modelURL,
                options: opts,
                cache: .default,
                cachePolicy: .persistent
            )
            resolved = specialized
            fromCache = false
            if let bmURL = bookmarkURL {
                try? specialized.bookmarkData.write(to: bmURL, options: .atomic)
            }
        }

        let finalModel = resolved!
        let latencyMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        let engine = try CoreAIEcoEngine(model: finalModel)
        let report = CoreAISpecializationReport(
            deviceArchitecture: deviceArchitectureName,
            functionNames: finalModel.functionNames,
            loadedFromPersistentCache: fromCache,
            specializationLatencyMs: latencyMs,
            preferredComputeUnit: unitLabel
        )
        return (engine, report)
    }

    /// Allocate a 16 KiB page-aligned UMA shared `MTLBuffer` for zero-copy ANE <-> GPU tensor sharing.
    public func allocateSharedTensorBuffer(byteCount: Int) throws -> any MTLBuffer {
        let aligned = max(16384, (byteCount + 16383) & ~16383)
        guard let buf = device.makeBuffer(length: aligned, options: .storageModeShared) else {
            throw CoreAIEcoEngineError.bufferAllocationFailed(aligned)
        }
        memset(buf.contents(), 0, aligned)
        return buf
    }

    /// Execute a named `InferenceFunction` directly over shared `MTLBuffer`s on `ComputeStream` with zero copies.
    public func executeZeroCopy(
        functionName: String,
        inputs: [String: CoreAIMetalTensorBinding],
        outputName: String,
        output: CoreAIMetalTensorBinding
    ) async throws {
        guard let fn = try model.loadFunction(named: functionName) else {
            throw CoreAIEcoEngineError.functionNotFound(functionName)
        }
        var asyncInputs: [String: InferenceFunction.AsyncValue] = [:]
        asyncInputs.reserveCapacity(inputs.count)
        for (name, bind) in inputs {
            asyncInputs[name] = unsafe InferenceFunction.AsyncValue(
                unsafeBuffer: bind.buffer,
                byteOffset: bind.byteOffset,
                scalarType: bind.scalarType,
                shape: bind.shape
            )
        }
        try encodeSingleOutput(fn: fn, asyncInputs: asyncInputs, outputName: outputName, output: output)
        await waitStreamCompleted()
    }

    private nonisolated func encodeSingleOutput(
        fn: InferenceFunction,
        asyncInputs: [String: InferenceFunction.AsyncValue],
        outputName: String,
        output: CoreAIMetalTensorBinding
    ) throws {
        var outMut = unsafe InferenceFunction.AsyncMutableValue(
            unsafeBuffer: output.buffer,
            byteOffset: output.byteOffset,
            scalarType: output.scalarType,
            shape: output.shape
        )
        var outViews = InferenceFunction.AsyncMutableViews()
        outViews.insert(&outMut, for: outputName)
        _ = try fn.encode(inputs: asyncInputs, outputViews: outViews, to: self.stream)
    }

    private func waitStreamCompleted() async {
        await self.stream.currentWorkCompleted()
    }
}
