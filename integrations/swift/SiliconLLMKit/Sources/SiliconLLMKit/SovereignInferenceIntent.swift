import AppIntents
import Foundation

/// Exposes zero-egress `SiliconLLM` + `FoundationModels` hybrid routing to Siri, Shortcuts, and Apple Intelligence.
public struct SovereignAnalyzeIntent: AppIntent {
    public static let title: LocalizedStringResource = "Analyze Regulated Text with Sovereign SiliconLLM"
    public static let description = IntentDescription(
        "Routes sensitive enterprise text across on-device Apple Foundation Models, sovereign SiliconLLM, and Private Cloud Compute."
    )

    @Parameter(title: "Prompt")
    public var prompt: String

    @Parameter(title: "Require Sovereign Open-Weight Model", default: false)
    public var requireOpenWeights: Bool

    @Parameter(title: "SiliconLLM Endpoint", default: "http://127.0.0.1:8080")
    public var endpointURL: String

    public init() {}

    public init(prompt: String, requireOpenWeights: Bool = false, endpointURL: String = "http://127.0.0.1:8080") {
        self.prompt = prompt
        self.requireOpenWeights = requireOpenWeights
        self.endpointURL = endpointURL
    }

    public func perform() async throws -> some IntentResult & ReturnsValue<String> {
        let url = URL(string: endpointURL) ?? URL(string: "http://127.0.0.1:8080")!
        let router = HybridAIRouter(siliconClient: SiliconLLMClient(baseURL: url))
        let result = try await router.generate(
            prompt: prompt,
            requiresDomainOpenWeights: requireOpenWeights
        )
        var summary = "[\(result.decision.selectedTier.rawValue)] \(result.outputText)"
        if let t = result.telemetry {
            summary += String(
                format: "\n(Telemetry: %.1f tok/s | %.1f W GPU | %.2f mJ/tok)",
                t.decodeTokPerSec,
                t.gpuPowerWatts,
                t.millijoulesPerToken
            )
        }
        return .result(value: summary)
    }
}

/// AppIntent allowing Solutions Engineers & IT Architects to size Apple Silicon hardware from Shortcuts or Siri.
public struct RecommendAppleSiliconHardwareIntent: AppIntent {
    public static let title: LocalizedStringResource = "Recommend Apple Silicon AI Hardware"
    public static let description = IntentDescription(
        "Recommends single-node MacBook Pro / Mac Studio vs. multi-node Thunderbolt 5 RDMA (`jaccl`) cluster sizing."
    )

    @Parameter(title: "Model Size (Billions of Parameters)", default: 30.5)
    public var modelParamsBillions: Double

    @Parameter(title: "Quantization Bits (2, 3, 4, or 16)", default: 3)
    public var quantizationBits: Int

    @Parameter(title: "Concurrent Users", default: 16)
    public var concurrentUsers: Int

    @Parameter(title: "Thunderbolt 5 RDMA Cables per Pair (1-3)", default: 3)
    public var tb5CablesPerPair: Int

    public init() {}

    public func perform() async throws -> some IntentResult & ReturnsValue<String> {
        let weightGiB = modelParamsBillions * (Double(quantizationBits) + 0.35) / 8.0
        let cables = max(1, min(3, tb5CablesPerPair))
        let fabricGbps = cables * 80
        let rdmaEngine = cables == 3 ? "Silicon3RailRDMA" : "jaccl"
        let recommendation: String
        if weightGiB <= 22.0 && concurrentUsers <= 4 {
            recommendation = "Single Node: MacBook Pro M5 Max (36–64 GB UMA) — fits \(String(format: "%.1f", weightGiB)) GiB weights on-device."
        } else if weightGiB <= 92.0 && concurrentUsers <= 32 {
            recommendation = "Single Node: Mac Studio M5 Max (128 GB UMA) — zero-cable sovereign node (195–349 tok/s single-user, up to B=32)."
        } else {
            recommendation = "Cluster: 2–4x Mac Studio M5 Max (256–512 GB UMA) over \(cables)x 80 Gbps (\(fabricGbps) Gbps bonded) Thunderbolt 5 Hardware RDMA (`\(rdmaEngine)`)."
        }
        return .result(value: recommendation)
    }
}

public struct SiliconLLMAppShortcuts: AppShortcutsProvider {
    public static var appShortcuts: [AppShortcut] {
        AppShortcut(
            intent: SovereignAnalyzeIntent(),
            phrases: [
                "Analyze sovereign text with \(.applicationName)",
                "Run \(.applicationName) hybrid router"
            ],
            shortTitle: "Sovereign AI Analyze",
            systemImageName: "cpu.fill"
        )
        AppShortcut(
            intent: RecommendAppleSiliconHardwareIntent(),
            phrases: [
                "Recommend Apple Silicon sizing with \(.applicationName)"
            ],
            shortTitle: "Size Apple Silicon AI",
            systemImageName: "server.rack"
        )
    }
}
