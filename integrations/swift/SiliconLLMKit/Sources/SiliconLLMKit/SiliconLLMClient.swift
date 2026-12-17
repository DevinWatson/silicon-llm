import Foundation

/// Hardware-counter telemetry returned by a sovereign `SiliconLLM` Mac or Thunderbolt 5 RDMA cluster node.
public struct AppleSiliconTelemetry: Codable, Sendable, Equatable {
    public let engine: String
    public let ttftMs: Double
    public let prefillTokPerSec: Double
    public let decodeTokPerSec: Double
    public let gpuPowerWatts: Double
    public let millijoulesPerToken: Double
    public let activeMemoryMiB: Double
    public let kvCacheMiB: Double

    enum CodingKeys: String, CodingKey {
        case engine
        case ttftMs = "ttft_ms"
        case prefillTokPerSec = "prefill_tok_s"
        case decodeTokPerSec = "decode_tok_s"
        case gpuPowerWatts = "gpu_watts"
        case millijoulesPerToken = "mj_per_token"
        case activeMemoryMiB = "active_mem_mib"
        case kvCacheMiB = "kv_cache_mib"
    }

    public init(
        engine: String,
        ttftMs: Double,
        prefillTokPerSec: Double,
        decodeTokPerSec: Double,
        gpuPowerWatts: Double,
        millijoulesPerToken: Double,
        activeMemoryMiB: Double,
        kvCacheMiB: Double
    ) {
        self.engine = engine
        self.ttftMs = ttftMs
        self.prefillTokPerSec = prefillTokPerSec
        self.decodeTokPerSec = decodeTokPerSec
        self.gpuPowerWatts = gpuPowerWatts
        self.millijoulesPerToken = millijoulesPerToken
        self.activeMemoryMiB = activeMemoryMiB
        self.kvCacheMiB = kvCacheMiB
    }
}

public struct SiliconChatMessage: Codable, Sendable, Equatable {
    public let role: String
    public let content: String

    public init(role: String, content: String) {
        self.role = role
        self.content = content
    }
}

public struct SiliconChatResponse: Sendable, Equatable {
    public let id: String
    public let model: String
    public let content: String
    public let promptTokens: Int
    public let completionTokens: Int
    public let telemetry: AppleSiliconTelemetry?
}

public struct SiliconSizingAdvisory: Codable, Sendable, Equatable {
    public let tier: String
    public let recommendedHardware: String
    public let interconnect: String
    public let strategy: String
    public let rationale: String
    public let tb5CablesPerPair: Int?
    public let tb5FabricGbps: Int?

    enum CodingKeys: String, CodingKey {
        case tier
        case recommendedHardware = "recommended_hardware"
        case interconnect
        case strategy
        case rationale
        case tb5CablesPerPair = "tb5_cables_per_pair"
        case tb5FabricGbps = "tb5_fabric_gbps"
    }
}

public enum SiliconLLMClientError: Error, LocalizedError, Sendable {
    case invalidHTTPStatus(Int, String)
    case emptyChoices

    public var errorDescription: String? {
        switch self {
        case let .invalidHTTPStatus(code, body):
            return "SiliconLLM HTTP \(code): \(body)"
        case .emptyChoices:
            return "SiliconLLM returned zero completion choices."
        }
    }
}

/// Async Swift 6 client for local or LAN-clustered `SiliconLLM` OpenAI-compatible servers (`silicon-llm serve`).
public struct SiliconLLMClient: Sendable {
    public let baseURL: URL
    public let defaultModel: String
    private let session: URLSession

    public init(
        baseURL: URL = URL(string: "http://127.0.0.1:8080")!,
        defaultModel: String = "Qwen2.5-7B-SiliconLLM-Fast",
        session: URLSession = .shared
    ) {
        self.baseURL = baseURL
        self.defaultModel = defaultModel
        self.session = session
    }

    private struct WireRequest: Encodable {
        let model: String
        let messages: [SiliconChatMessage]
        let max_tokens: Int
        let temperature: Double
    }

    private struct WireResponse: Decodable {
        struct Choice: Decodable {
            let message: SiliconChatMessage
        }
        struct Usage: Decodable {
            let prompt_tokens: Int
            let completion_tokens: Int
        }
        let id: String
        let model: String
        let choices: [Choice]
        let usage: Usage
        let apple_silicon_telemetry: AppleSiliconTelemetry?
    }

    public func chatCompletion(
        messages: [SiliconChatMessage],
        model: String? = nil,
        maxTokens: Int = 256
    ) async throws -> SiliconChatResponse {
        let endpoint = baseURL.appendingPathComponent("v1/chat/completions")
        var request = URLRequest(url: endpoint)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        let payload = WireRequest(
            model: model ?? defaultModel,
            messages: messages,
            max_tokens: maxTokens,
            temperature: 0.0
        )
        request.httpBody = try JSONEncoder().encode(payload)

        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse else {
            throw SiliconLLMClientError.invalidHTTPStatus(-1, "Non-HTTP response")
        }
        guard (200..<300).contains(http.statusCode) else {
            let text = String(data: data, encoding: .utf8) ?? ""
            throw SiliconLLMClientError.invalidHTTPStatus(http.statusCode, text)
        }

        let decoded = try JSONDecoder().decode(WireResponse.self, from: data)
        guard let first = decoded.choices.first else {
            throw SiliconLLMClientError.emptyChoices
        }

        let telemetry = decoded.apple_silicon_telemetry ?? Self.parseTelemetryHeaders(http)
        return SiliconChatResponse(
            id: decoded.id,
            model: decoded.model,
            content: first.message.content,
            promptTokens: decoded.usage.prompt_tokens,
            completionTokens: decoded.usage.completion_tokens,
            telemetry: telemetry
        )
    }

    public func recommendSizing(
        modelParamsBillions: Double,
        bits: Int = 3,
        concurrentUsers: Int = 1,
        contextLength: Int = 8192,
        tb5CablesPerPair: Int = 3
    ) async throws -> SiliconSizingAdvisory {
        let clampedCables = max(1, min(3, tb5CablesPerPair))
        var comps = URLComponents(url: baseURL.appendingPathComponent("v1/sizing"), resolvingAgainstBaseURL: false)!
        comps.queryItems = [
            URLQueryItem(name: "params_b", value: String(modelParamsBillions)),
            URLQueryItem(name: "bits", value: String(bits)),
            URLQueryItem(name: "users", value: String(concurrentUsers)),
            URLQueryItem(name: "context", value: String(contextLength)),
            URLQueryItem(name: "tb5_cables", value: String(clampedCables)),
        ]
        let (data, response) = try await session.data(from: comps.url!)
        guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            let code = (response as? HTTPURLResponse)?.statusCode ?? -1
            throw SiliconLLMClientError.invalidHTTPStatus(code, String(data: data, encoding: .utf8) ?? "")
        }
        return try JSONDecoder().decode(SiliconSizingAdvisory.self, from: data)
    }

    private static func parseTelemetryHeaders(_ http: HTTPURLResponse) -> AppleSiliconTelemetry? {
        guard let tokStr = http.value(forHTTPHeaderField: "X-Apple-Silicon-Tok-Per-Sec"),
              let tokPerSec = Double(tokStr) else {
            return nil
        }
        let engine = http.value(forHTTPHeaderField: "X-Apple-Silicon-Engine") ?? "SiliconLLM-C++20"
        let watts = Double(http.value(forHTTPHeaderField: "X-Apple-Silicon-GPU-Watts") ?? "") ?? 0.0
        let mj = Double(http.value(forHTTPHeaderField: "X-Apple-Silicon-mJ-Per-Token") ?? "") ?? 0.0
        let kv = Double(http.value(forHTTPHeaderField: "X-Apple-Silicon-KV-Cache-MiB") ?? "") ?? 0.0
        return AppleSiliconTelemetry(
            engine: engine,
            ttftMs: 0.0,
            prefillTokPerSec: 0.0,
            decodeTokPerSec: tokPerSec,
            gpuPowerWatts: watts,
            millijoulesPerToken: mj,
            activeMemoryMiB: 0.0,
            kvCacheMiB: kv
        )
    }
}
