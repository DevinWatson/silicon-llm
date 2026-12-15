import Foundation

public enum DataSensitivityTier: String, Codable, Sendable, CaseIterable {
    /// Non-sensitive UI text suitable for Apple Foundation Models (`SystemLanguageModel`) or PCC.
    case publicGeneral = "PUBLIC_GENERAL"
    /// Internal business content allowed on Apple Private Cloud Compute (with PII scrubbing) or local Mac.
    case internalEnterprise = "INTERNAL_ENTERPRISE"
    /// Regulated HIPAA PHI, FINRA/PCI PII, customer secrets, or sovereign IP — strictly on-premise Mac / Mac Studio cluster.
    case regulatedSovereign = "REGULATED_SOVEREIGN"
}

public struct ComplianceScanResult: Sendable, Equatable {
    public let sensitivity: DataSensitivityTier
    public let detectedEntities: [String]
    public let estimatedTokenCount: Int
    public let redactedPrompt: String

    public var containsRegulatedIdentifiers: Bool {
        !detectedEntities.isEmpty
    }
}

/// Deterministic zero-latency PII/PHI/secret classifier and redactor for enterprise hybrid routing.
public struct DataClassificationGuard: Sendable {
    public init() {}

    private static let patterns: [(label: String, pattern: String, replacement: String)] = [
        ("SSN", #"\b\d{3}-\d{2}-\d{4}\b"#, "[REDACTED_SSN]"),
        ("HIPAA_MRN", #"\bMRN[:\s#-]*[A-Z0-9-]{4,}\b"#, "[REDACTED_MRN]"),
        ("CREDIT_CARD", #"\b(?:\d[ -]*?){13,16}\b"#, "[REDACTED_PAN]"),
        ("PRIVATE_KEY", #"-----BEGIN [A-Z ]*PRIVATE KEY-----"#, "[REDACTED_PRIVATE_KEY]"),
        ("API_SECRET", #"\b(?:sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b"#, "[REDACTED_SECRET]"),
        ("CLINICAL_DOB", #"\bDOB[:\s]*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"#, "[REDACTED_DOB]"),
    ]

    private static let regulatedKeywords: [String] = [
        "hipaa", "patient", "discharge summary", "icd-10", "finra", "material non-public", "mnpi", "itar", "fedramp"
    ]

    public func inspect(_ prompt: String, explicitTier: DataSensitivityTier? = nil) -> ComplianceScanResult {
        var detected: [String] = []
        var redacted = prompt

        for rule in Self.patterns {
            guard let regex = try? NSRegularExpression(pattern: rule.pattern, options: [.caseInsensitive]) else {
                continue
            }
            let fullRange = NSRange(redacted.startIndex..<redacted.endIndex, in: redacted)
            if regex.firstMatch(in: redacted, options: [], range: fullRange) != nil {
                detected.append(rule.label)
                redacted = regex.stringByReplacingMatches(
                    in: redacted,
                    options: [],
                    range: fullRange,
                    withTemplate: rule.replacement
                )
            }
        }

        let lower = prompt.lowercased()
        let hasRegulatedKeyword = Self.regulatedKeywords.contains { lower.contains($0) }
        let estimatedTokens = max(1, (prompt.utf8.count + 3) / 4)

        let tier: DataSensitivityTier
        if let explicitTier {
            tier = (!detected.isEmpty || hasRegulatedKeyword) ? .regulatedSovereign : explicitTier
        } else if !detected.isEmpty || hasRegulatedKeyword {
            tier = .regulatedSovereign
        } else if estimatedTokens > 2048 {
            tier = .internalEnterprise
        } else {
            tier = .publicGeneral
        }

        return ComplianceScanResult(
            sensitivity: tier,
            detectedEntities: detected,
            estimatedTokenCount: estimatedTokens,
            redactedPrompt: redacted
        )
    }
}
