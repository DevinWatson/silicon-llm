import Foundation
import SiliconLLMKit

@main
struct SiliconHybridDemo {
    static func main() async {
        let router = HybridAIRouter()
        let availability = router.probePlatformAvailability()

        print("=== SiliconLLMKit: 3-Tier Apple Enterprise AI Router (macOS 27 / Swift 6) ===")
        print("  • Tier 1 SystemLanguageModel.default : available=\(availability.onDeviceFoundationModelAvailable), contextSize=\(availability.onDeviceContextSize)")
        print("  • Tier 3 PrivateCloudComputeModel    : available=\(availability.privateCloudComputeAvailable), quotaLimitReached=\(availability.privateCloudQuotaReached)")
        print("  • Tier 2 Sovereign SiliconLLM        : http://127.0.0.1:8080 (Metal 4 NAX + C++20 Graph)")
        print("")

        let workloads: [(String, String, Bool)] = [
            (
                "1. Everyday UI Notification Triage",
                "Summarize this calendar invite into 3 bullet points: Q4 Design Sync on Thursday at 10am PST.",
                false
            ),
            (
                "2. Regulated HIPAA Clinical Note (PHI / MRN + SSN)",
                "Extract ICD-10 JSON from discharge summary: Patient MRN-884920, SSN 123-45-6789, DOB 04/19/1971 presented with acute atrial fibrillation.",
                false
            ),
            (
                "3. Regulated Financial SQL Synthesis (Domain Open-Weights)",
                "Write an ANSI SQLite query computing 90-day trailing net revenue retention by enterprise cohort.",
                true
            ),
        ]

        for (title, prompt, needsSQL) in workloads {
            let decision = router.evaluateRoute(
                prompt: prompt,
                requiresStructuredSQLOrCode: needsSQL
            )
            print("[\(title)]")
            print("  Selected Tier : \(decision.selectedTier.rawValue)")
            print("  Sensitivity   : \(decision.complianceScan.sensitivity.rawValue) (entities: \(decision.complianceScan.detectedEntities))")
            print("  Redacted Copy : \(decision.complianceScan.redactedPrompt)")
            print("  Rationale     : \(decision.rationale)\n")
        }
    }
}
