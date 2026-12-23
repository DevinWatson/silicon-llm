import AppIntents
import Foundation
import XCTest
@testable import SiliconLLMKit

private final class MockSiliconURLProtocol: URLProtocol, @unchecked Sendable {
    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        guard let url = request.url else { return }
        let body: String
        if url.path.contains("/v1/sizing") {
            let comps = URLComponents(url: url, resolvingAgainstBaseURL: false)
            let cables = Int(comps?.queryItems?.first(where: { $0.name == "tb5_cables" })?.value ?? "3") ?? 3
            let paramsB = Double(comps?.queryItems?.first(where: { $0.name == "params_b" })?.value ?? "30.5") ?? 30.5
            let fabricGbps = cables * 80
            if paramsB >= 70.0 {
                body = """
                {
                  "tier": "cluster_2node_rdma",
                  "recommended_hardware": "2-Node Mac Studio Sovereign Cluster (2x M5 Max = 256 GB UMA, \(cables)x TB5 \(fabricGbps) Gbps)",
                  "interconnect": "\(cables)x 80 Gbps = \(fabricGbps) Gbps Thunderbolt 5 Hardware RDMA",
                  "strategy": "SiliconLLM-O1 (C++20 TP+TreeSpec \(cables)x TB5 \(fabricGbps) Gbps RDMA)",
                  "rationale": "Spans 256 GiB combined UMA over \(cables)x TB5 (\(fabricGbps) Gbps) bonded RDMA.",
                  "tb5_cables_per_pair": \(cables),
                  "tb5_fabric_gbps": \(fabricGbps)
                }
                """
            } else {
                body = """
                {
                  "tier": "single_workstation",
                  "recommended_hardware": "1x Mac Studio (M5 Max, 128 GB Unified Memory)",
                  "interconnect": "Internal 614 GB/s UMA (no external fabric needed)",
                  "strategy": "Single-node SiliconLLM (3-bit Hadamard-GPTQ + C++20 TreeSpec / Continuous Batching)",
                  "rationale": "Total working set fits comfortably within 118 GiB wired Metal limit.",
                  "tb5_cables_per_pair": 0,
                  "tb5_fabric_gbps": 0
                }
                """
            }
        } else {
            body = """
            {
              "id": "chatcmpl-test123",
              "model": "Qwen2.5-7B-SiliconLLM-Fast",
              "choices": [
                {
                  "index": 0,
                  "message": { "role": "assistant", "content": "{\\"status\\":\\"sovereign_ok\\"}" },
                  "finish_reason": "stop"
                }
              ],
              "usage": { "prompt_tokens": 24, "completion_tokens": 12, "total_tokens": 36 },
              "apple_silicon_telemetry": {
                "engine": "SiliconLLM-C++20-Fast",
                "ttft_ms": 4.2,
                "prefill_tok_s": 5714.0,
                "decode_tok_s": 349.4,
                "gpu_watts": 34.8,
                "mj_per_token": 99.6,
                "active_mem_mib": 3218.4,
                "kv_cache_mib": 12.5
              }
            }
            """
        }
        let data = Data(body.utf8)
        let response = HTTPURLResponse(
            url: url,
            statusCode: 200,
            httpVersion: "HTTP/1.1",
            headerFields: [
                "Content-Type": "application/json",
                "X-Apple-Silicon-Tok-Per-Sec": "349.4",
                "X-Apple-Silicon-mJ-Per-Token": "99.6",
            ]
        )!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: data)
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}

final class SiliconLLMKitTests: XCTestCase {
    private func makeMockClient() -> SiliconLLMClient {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [MockSiliconURLProtocol.self]
        let session = URLSession(configuration: config)
        return SiliconLLMClient(baseURL: URL(string: "http://silicon-mock.local")!, session: session)
    }

    func testTier1OnDeviceFoundationModelRouteForShortPublicPrompt() {
        let router = HybridAIRouter(siliconClient: makeMockClient())
        let decision = router.evaluateRoute(prompt: "Draft a two-sentence welcome note for incoming faculty.")
        XCTAssertEqual(decision.selectedTier, .appleFoundationModelOnDevice)
        XCTAssertEqual(decision.complianceScan.sensitivity, .publicGeneral)
        XCTAssertTrue(decision.complianceScan.detectedEntities.isEmpty)
    }

    func testTier2SovereignSiliconLLMRouteForHIPAAAndSSNAndRedaction() {
        let router = HybridAIRouter(siliconClient: makeMockClient())
        let prompt = "Patient MRN-902104 (SSN 123-45-6789, DOB 09/14/1980) discharged on apixaban."
        let decision = router.evaluateRoute(prompt: prompt)
        XCTAssertEqual(decision.selectedTier, .sovereignSiliconLLM)
        XCTAssertEqual(decision.complianceScan.sensitivity, .regulatedSovereign)
        XCTAssertTrue(decision.complianceScan.detectedEntities.contains("SSN"))
        XCTAssertTrue(decision.complianceScan.detectedEntities.contains("HIPAA_MRN"))
        XCTAssertFalse(decision.complianceScan.redactedPrompt.contains("123-45-6789"))
        XCTAssertTrue(decision.complianceScan.redactedPrompt.contains("[REDACTED_SSN]"))
    }

    func testTier3PrivateCloudComputeRouteForMediumPublicPrompt() {
        let router = HybridAIRouter(siliconClient: makeMockClient(), onDeviceTokenCeiling: 128)
        let mediumPrompt = String(repeating: "Apple Silicon unified memory architecture review. ", count: 25)
        let decision = router.evaluateRoute(
            prompt: mediumPrompt,
            allowPrivateCloudCompute: true,
            preferOnDeviceFoundationModel: true
        )
        XCTAssertEqual(decision.selectedTier, .applePrivateCloudCompute)
    }

    func testLongContextEnterpriseRAGRoutesToSiliconLLMO1() {
        let router = HybridAIRouter(siliconClient: makeMockClient(), onDeviceTokenCeiling: 128)
        let longPrompt = String(repeating: "Enterprise governance audit clause 4.2 compliance log. ", count: 800)
        let decision = router.evaluateRoute(prompt: longPrompt)
        XCTAssertEqual(decision.selectedTier, .sovereignSiliconLLM)
    }

    func testSiliconLLMClientDecodesAppleSiliconTelemetryAndExecutesSovereignRoute() async throws {
        let client = makeMockClient()
        let router = HybridAIRouter(siliconClient: client)
        let result = try await router.generate(
            prompt: "Patient MRN-441100 clinical summary JSON",
            maxTokens: 64
        )
        XCTAssertEqual(result.decision.selectedTier, .sovereignSiliconLLM)
        XCTAssertEqual(result.outputText, "{\"status\":\"sovereign_ok\"}")
        let telemetry = try XCTUnwrap(result.telemetry)
        XCTAssertEqual(telemetry.decodeTokPerSec, 349.4, accuracy: 0.01)
        XCTAssertEqual(telemetry.millijoulesPerToken, 99.6, accuracy: 0.01)

        let sizing = try await client.recommendSizing(modelParamsBillions: 30.5, bits: 3, concurrentUsers: 16)
        XCTAssertEqual(sizing.tier, "single_workstation")
    }

    func testPlatformAvailabilityProbeAndAppIntentExecution() async throws {
        let router = HybridAIRouter(siliconClient: makeMockClient())
        let availability = router.probePlatformAvailability()
        XCTAssertGreaterThanOrEqual(availability.onDeviceContextSize, 0)

        let intent = RecommendAppleSiliconHardwareIntent()
        intent.modelParamsBillions = 70.6
        intent.quantizationBits = 16
        intent.concurrentUsers = 8
        let result = try await intent.perform()
        XCTAssertNotNil(result.value)
        XCTAssertTrue(result.value?.contains("Thunderbolt 5 Hardware RDMA") == true)
        XCTAssertTrue(result.value?.contains("240 Gbps bonded") == true)
        XCTAssertTrue(result.value?.contains("Silicon3RailRDMA") == true)
    }

    func testThunderbolt5MultiCableBondingSizingAndIntent() async throws {
        let client = makeMockClient()
        let sizing3x = try await client.recommendSizing(
            modelParamsBillions: 70.6,
            bits: 16,
            concurrentUsers: 8,
            contextLength: 32768
        )
        XCTAssertEqual(sizing3x.tier, "cluster_2node_rdma")
        XCTAssertEqual(sizing3x.tb5CablesPerPair, 3)
        XCTAssertEqual(sizing3x.tb5FabricGbps, 240)
        XCTAssertTrue(sizing3x.interconnect.contains("240 Gbps"))

        let sizing2x = try await client.recommendSizing(
            modelParamsBillions: 70.6,
            bits: 16,
            concurrentUsers: 8,
            contextLength: 32768,
            tb5CablesPerPair: 2
        )
        XCTAssertEqual(sizing2x.tb5CablesPerPair, 2)
        XCTAssertEqual(sizing2x.tb5FabricGbps, 160)

        let intent1x = RecommendAppleSiliconHardwareIntent()
        intent1x.modelParamsBillions = 70.6
        intent1x.quantizationBits = 16
        intent1x.concurrentUsers = 8
        intent1x.tb5CablesPerPair = 1
        let res1x = try await intent1x.perform()
        XCTAssertTrue(res1x.value?.contains("1x 80 Gbps (80 Gbps bonded)") == true)
        XCTAssertTrue(res1x.value?.contains("jaccl") == true)
    }

    func testEnterpriseTCOCalculator3xTB5SavingsAndPayback() {
        let calc = EnterpriseTCOCalculator()
        let proj = calc.evaluate(
            EnterpriseTCOInputs(
                dailyMillionsOfTokens: 150.0,
                modelParamsBillions: 30.5,
                quantizationBits: 4,
                concurrentUsers: 64,
                contextLength: 32768,
                tb5CablesPerPair: 3,
                useO1DeltaNet: true
            )
        )
        XCTAssertEqual(proj.nodeCount, 2)
        XCTAssertEqual(proj.tb5FabricGbps, 240)
        XCTAssertEqual(proj.tb5PeakBandwidthGBps, 27.71, accuracy: 0.01)
        XCTAssertLessThan(proj.applePerMillionTokensUSD, 0.12)
        XCTAssertGreaterThan(proj.threeYearSavingsVsCloudUSD, 300_000.0)
        XCTAssertLessThan(proj.paybackDaysVsCloudAPI, 60)
    }

    func testCoreAIEcoEngineHardwareCapabilitiesProbe() {
        XCTAssertTrue(CoreAIEcoEngine.isNeuralEngineAvailable)
        let arch = CoreAIEcoEngine.deviceArchitectureName
        XCTAssertFalse(arch.isEmpty)
    }
}
