import Foundation
import FoundationModels

/// The 3 execution tiers in Apple's enterprise AI architecture.
public enum AppleInferenceTier: String, Codable, Sendable, Equatable {
    /// Tier 1: Apple Foundation Models (`SystemLanguageModel.default`) running in-OS on ANE/GPU.
    case appleFoundationModelOnDevice = "TIER1_APPLE_FOUNDATION_MODEL_ON_DEVICE"
    /// Tier 2: Sovereign open-weight `SiliconLLM` (single MacBook Pro / Mac Studio or Thunderbolt 5 `jaccl` RDMA cluster).
    case sovereignSiliconLLM = "TIER2_SOVEREIGN_SILICON_LLM"
    /// Tier 3: Apple Private Cloud Compute (`PrivateCloudComputeLanguageModel`) with cryptographic attestation.
    case applePrivateCloudCompute = "TIER3_APPLE_PRIVATE_CLOUD_COMPUTE"
}

public struct HybridRoutingDecision: Sendable, Equatable {
    public let selectedTier: AppleInferenceTier
    public let rationale: String
    public let complianceScan: ComplianceScanResult
    public let requiresDomainOpenWeights: Bool
    public let allowCloudBurst: Bool
}

public struct HybridGenerationResult: Sendable, Equatable {
    public let decision: HybridRoutingDecision
    public let outputText: String
    public let telemetry: AppleSiliconTelemetry?
}

public struct ApplePlatformModelAvailability: Sendable, Equatable {
    public let onDeviceFoundationModelAvailable: Bool
    public let onDeviceContextSize: Int
    public let privateCloudComputeAvailable: Bool
    public let privateCloudQuotaReached: Bool
}

/// Reference 3-Tier Enterprise AI Router combining Apple's `FoundationModels` framework
/// (`SystemLanguageModel` + `PrivateCloudComputeLanguageModel`) with sovereign `SiliconLLM`.
public struct HybridAIRouter: Sendable {
    public let siliconClient: SiliconLLMClient
    public let classifier: DataClassificationGuard
    public let onDeviceTokenCeiling: Int

    public init(
        siliconClient: SiliconLLMClient = SiliconLLMClient(),
        classifier: DataClassificationGuard = DataClassificationGuard(),
        onDeviceTokenCeiling: Int = 2048
    ) {
        self.siliconClient = siliconClient
        self.classifier = classifier
        self.onDeviceTokenCeiling = onDeviceTokenCeiling
    }

    /// Queries live macOS 27 `FoundationModels` availability across On-Device AFM and Private Cloud Compute.
    public func probePlatformAvailability() -> ApplePlatformModelAvailability {
        let afm = SystemLanguageModel.default
        let pcc = PrivateCloudComputeLanguageModel()
        return ApplePlatformModelAvailability(
            onDeviceFoundationModelAvailable: afm.isAvailable,
            onDeviceContextSize: afm.contextSize,
            privateCloudComputeAvailable: pcc.isAvailable,
            privateCloudQuotaReached: pcc.quotaUsage.isLimitReached
        )
    }

    /// Pure deterministic policy engine mapping enterprise workload attributes to Tier 1, Tier 2, or Tier 3.
    public func evaluateRoute(
        prompt: String,
        explicitSensitivity: DataSensitivityTier? = nil,
        requiresDomainOpenWeights: Bool = false,
        requiresStructuredSQLOrCode: Bool = false,
        allowPrivateCloudCompute: Bool = true,
        preferOnDeviceFoundationModel: Bool = true
    ) -> HybridRoutingDecision {
        let scan = classifier.inspect(prompt, explicitTier: explicitSensitivity)

        // Rule 1: Regulated HIPAA/FINRA/ITAR data, raw PII/PHI identifiers, or custom open-weight/SQL tasks
        // stay 100% inside the enterprise perimeter on sovereign SiliconLLM (local Mac or TB5 RDMA Mac Studio).
        if scan.sensitivity == .regulatedSovereign || scan.containsRegulatedIdentifiers {
            return HybridRoutingDecision(
                selectedTier: .sovereignSiliconLLM,
                rationale: "Regulated data or PII/PHI identifiers (\(scan.detectedEntities.joined(separator: ", "))) detected; enforcing zero-egress on-premise SiliconLLM execution.",
                complianceScan: scan,
                requiresDomainOpenWeights: requiresDomainOpenWeights,
                allowCloudBurst: false
            )
        }

        if requiresDomainOpenWeights || requiresStructuredSQLOrCode {
            return HybridRoutingDecision(
                selectedTier: .sovereignSiliconLLM,
                rationale: "Workload requires domain-tuned open weights (7B–70B) or verified SQL/code synthesis on SiliconLLM Metal 4 NAX.",
                complianceScan: scan,
                requiresDomainOpenWeights: true,
                allowCloudBurst: allowPrivateCloudCompute
            )
        }

        // Rule 2: Long-context (>2K–32K+ tokens) RAG routes to SiliconLLM-O1 (75% O(1) GatedDeltaNet linear KV memory).
        if scan.estimatedTokenCount > onDeviceTokenCeiling {
            if allowPrivateCloudCompute && scan.estimatedTokenCount <= 8192 && scan.sensitivity == .publicGeneral {
                return HybridRoutingDecision(
                    selectedTier: .applePrivateCloudCompute,
                    rationale: "Medium-context (\(scan.estimatedTokenCount) est. tokens) public workload eligible for attested Apple Private Cloud Compute burst.",
                    complianceScan: scan,
                    requiresDomainOpenWeights: false,
                    allowCloudBurst: true
                )
            }
            return HybridRoutingDecision(
                selectedTier: .sovereignSiliconLLM,
                rationale: "Long-context (\(scan.estimatedTokenCount) est. tokens) enterprise RAG routed to SiliconLLM-O1 O(1) GatedDeltaNet on Unified Memory.",
                complianceScan: scan,
                requiresDomainOpenWeights: false,
                allowCloudBurst: false
            )
        }

        // Rule 3: Short, non-regulated everyday summarization/extraction runs at zero marginal cost on SystemLanguageModel.default.
        if preferOnDeviceFoundationModel {
            return HybridRoutingDecision(
                selectedTier: .appleFoundationModelOnDevice,
                rationale: "Short (\(scan.estimatedTokenCount) est. tokens), non-regulated prompt fits Apple Foundation Models (`SystemLanguageModel.default`) in-OS.",
                complianceScan: scan,
                requiresDomainOpenWeights: false,
                allowCloudBurst: allowPrivateCloudCompute
            )
        }

        if allowPrivateCloudCompute {
            return HybridRoutingDecision(
                selectedTier: .applePrivateCloudCompute,
                rationale: "Non-regulated burst workload routed to Apple Private Cloud Compute (`PrivateCloudComputeLanguageModel`).",
                complianceScan: scan,
                requiresDomainOpenWeights: false,
                allowCloudBurst: true
            )
        }

        return HybridRoutingDecision(
            selectedTier: .sovereignSiliconLLM,
            rationale: "Cloud burst disabled by policy; routing to sovereign SiliconLLM.",
            complianceScan: scan,
            requiresDomainOpenWeights: false,
            allowCloudBurst: false
        )
    }

    /// Executes the prompt on the chosen tier, automatically falling back to sovereign `SiliconLLM`
    /// if Apple Intelligence / PCC is disabled on a headless enterprise Mac Studio node.
    public func generate(
        prompt: String,
        systemInstructions: String = "You are a concise, accurate enterprise AI assistant running on Apple Silicon.",
        explicitSensitivity: DataSensitivityTier? = nil,
        requiresDomainOpenWeights: Bool = false,
        requiresStructuredSQLOrCode: Bool = false,
        allowPrivateCloudCompute: Bool = true,
        maxTokens: Int = 256
    ) async throws -> HybridGenerationResult {
        let decision = evaluateRoute(
            prompt: prompt,
            explicitSensitivity: explicitSensitivity,
            requiresDomainOpenWeights: requiresDomainOpenWeights,
            requiresStructuredSQLOrCode: requiresStructuredSQLOrCode,
            allowPrivateCloudCompute: allowPrivateCloudCompute
        )

        switch decision.selectedTier {
        case .appleFoundationModelOnDevice:
            let model = SystemLanguageModel.default
            if model.isAvailable {
                let session = LanguageModelSession(model: model, instructions: systemInstructions)
                let response = try await session.respond(to: prompt)
                return HybridGenerationResult(decision: decision, outputText: response.content, telemetry: nil)
            }
            // Headless Mac Studio / MDM fleet fallback -> Sovereign SiliconLLM
            return try await runSovereign(prompt: prompt, systemInstructions: systemInstructions, decision: decision, maxTokens: maxTokens)

        case .applePrivateCloudCompute:
            let pcc = PrivateCloudComputeLanguageModel()
            if pcc.isAvailable && !pcc.quotaUsage.isLimitReached {
                // Enforce defense-in-depth PII redaction before leaving the device.
                let safePrompt = decision.complianceScan.redactedPrompt
                let session = LanguageModelSession(model: pcc, instructions: systemInstructions)
                let response = try await session.respond(to: safePrompt)
                return HybridGenerationResult(decision: decision, outputText: response.content, telemetry: nil)
            }
            return try await runSovereign(prompt: prompt, systemInstructions: systemInstructions, decision: decision, maxTokens: maxTokens)

        case .sovereignSiliconLLM:
            return try await runSovereign(prompt: prompt, systemInstructions: systemInstructions, decision: decision, maxTokens: maxTokens)
        }
    }

    private func runSovereign(
        prompt: String,
        systemInstructions: String,
        decision: HybridRoutingDecision,
        maxTokens: Int
    ) async throws -> HybridGenerationResult {
        let resp = try await siliconClient.chatCompletion(
            messages: [
                SiliconChatMessage(role: "system", content: systemInstructions),
                SiliconChatMessage(role: "user", content: prompt),
            ],
            maxTokens: maxTokens
        )
        return HybridGenerationResult(
            decision: decision,
            outputText: resp.content,
            telemetry: resp.telemetry
        )
    }
}
