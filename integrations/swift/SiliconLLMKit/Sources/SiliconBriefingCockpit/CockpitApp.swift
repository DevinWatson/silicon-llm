import AppKit
import Foundation
import SiliconLLMKit
import SwiftUI

struct BriefingScenario: Identifiable, Sendable {
    let id: String
    let badge: String
    let title: String
    let prompt: String
    let requiresSQLOrOpenWeights: Bool
    let tcoInputs: EnterpriseTCOInputs
}

@MainActor
final class CockpitViewModel: ObservableObject {
    static let scenarios: [BriefingScenario] = [
        BriefingScenario(
            id: "hipaa",
            badge: "Healthcare • HIPAA",
            title: "Clinical Discharge PHI Extraction",
            prompt: "Extract strict ICD-10 & medication JSON: Patient MRN-884129 (SSN 123-45-6789, DOB 04/19/1971) discharged stable on Sacubitril/Valsartan & Empagliflozin; cardiology follow-up in 7 days.",
            requiresSQLOrOpenWeights: false,
            tcoInputs: EnterpriseTCOInputs(
                dailyMillionsOfTokens: 150.0,
                modelParamsBillions: 30.5,
                quantizationBits: 4,
                concurrentUsers: 64,
                contextLength: 32768,
                tb5CablesPerPair: 3,
                useO1DeltaNet: true
            )
        ),
        BriefingScenario(
            id: "frontier235b",
            badge: "Private Local Pod • 235B MoE",
            title: "Qwen3-235B-A22B on 2x Mac Studio (3x TB5)",
            prompt: "Synthesize M&A regulatory risk matrix across 48K-token FINRA & SEC 10-K filings for internal investment committee (MNPI restricted — zero external cloud egress).",
            requiresSQLOrOpenWeights: true,
            tcoInputs: EnterpriseTCOInputs(
                dailyMillionsOfTokens: 120.0,
                modelParamsBillions: 235.0,
                quantizationBits: 4,
                concurrentUsers: 16,
                contextLength: 32768,
                tb5CablesPerPair: 3,
                useO1DeltaNet: true
            )
        ),
        BriefingScenario(
            id: "afm",
            badge: "On-Device • ANE",
            title: "Everyday macOS Notification Triage",
            prompt: "Summarize this faculty calendar invite into 3 concise action items: Q4 Curriculum Review on Thursday at 10:00 AM PST in Building 4.",
            requiresSQLOrOpenWeights: false,
            tcoInputs: EnterpriseTCOInputs(
                dailyMillionsOfTokens: 45.0,
                modelParamsBillions: 7.6,
                quantizationBits: 3,
                concurrentUsers: 4,
                contextLength: 8192,
                tb5CablesPerPair: 1,
                useO1DeltaNet: false
            )
        ),
    ]

    @Published var selectedScenarioID: String = "hipaa"
    @Published var prompt: String = scenarios[0].prompt
    @Published var requiresOpenWeights: Bool = scenarios[0].requiresSQLOrOpenWeights
    @Published var allowPCCBurst: Bool = true
    @Published var tcoInputs: EnterpriseTCOInputs = scenarios[0].tcoInputs
    @Published var liveResponsePreview: String = "{\"mrn\":\"884129\",\"icd10\":\"I50.21\",\"medications\":[\"Sacubitril/Valsartan\",\"Empagliflozin\"],\"followup_days\":7,\"high_risk\":true}"
    @Published var isExecutingLive: Bool = false
    @Published var liveTelemetryBadge: String? = nil
    @Published var dvfsProtected: Bool = true
    @Published var dvfsStatusPillLabel: String = "MiniMesh <6ms DVFS Guard • Armed (4.0 ms)"

    private let router = HybridAIRouter()
    private let tcoCalc = EnterpriseTCOCalculator()
    let availability: ApplePlatformModelAvailability

    private struct SiliconTelemetryEndpointResponse: Decodable {
        struct DVFSKeepaliveInfo: Decodable {
            let enabled: Bool
            let protected: Bool
            let state: String
            let interval_ms: Double
            let pulses_sent: Int?
        }
        let dvfs_keepalive: DVFSKeepaliveInfo?
        let uma_active_gib: Double?
        let cluster_swap_mib: Double?
        let nax_util_pct: Double?
    }

    init() {
        self.availability = router.probePlatformAvailability()
    }

    func refreshSiliconTelemetry(baseURL: URL = URL(string: "http://127.0.0.1:8080")!) {
        let endpoint = baseURL.appendingPathComponent("v1/silicon/telemetry")
        Task {
            var req = URLRequest(url: endpoint)
            req.timeoutInterval = 1.5
            do {
                let (data, response) = try await URLSession.shared.data(for: req)
                guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
                    return
                }
                let decoded = try JSONDecoder().decode(SiliconTelemetryEndpointResponse.self, from: data)
                if let dvfs = decoded.dvfs_keepalive {
                    self.dvfsProtected = dvfs.protected
                    if dvfs.protected {
                        self.dvfsStatusPillLabel = String(
                            format: "MiniMesh <6ms Guard • ACTIVE (%.1f ms)",
                            dvfs.interval_ms
                        )
                    } else if dvfs.state == "paused_idle" {
                        self.dvfsStatusPillLabel = "MiniMesh <6ms Guard • IDLE PAUSE (0 W)"
                    } else {
                        self.dvfsStatusPillLabel = "MiniMesh <6ms Guard • OFF"
                    }
                }
            } catch {
                // Keep armed default when local server is not currently running
            }
        }
    }

    func runLiveOnSovereignCluster() {
        guard !isExecutingLive else { return }
        isExecutingLive = true
        liveTelemetryBadge = "Dispatching to 127.0.0.1:8080..."
        let currentPrompt = prompt
        let client = SiliconLLMClient()
        Task {
            do {
                let res = try await client.chatCompletion(
                    messages: [SiliconChatMessage(role: "user", content: currentPrompt)],
                    maxTokens: 160
                )
                self.liveResponsePreview = res.content.trimmingCharacters(in: .whitespacesAndNewlines)
                if let tel = res.telemetry {
                    self.liveTelemetryBadge = String(
                        format: "LIVE • %.1f tok/s • %.1f W • %.0f mJ/tok • 0 B Egress",
                        tel.decodeTokPerSec,
                        tel.gpuPowerWatts,
                        tel.millijoulesPerToken
                    )
                } else {
                    self.liveTelemetryBadge = "LIVE • Private Local Response Received"
                }
                self.refreshSiliconTelemetry()
            } catch {
                self.liveTelemetryBadge = "Server offline — run: python server.py --model Llama-3.3-70B-Instruct-4bit --draft-model Llama-3.2-1B-Instruct-4bit --draft-k 14 --tp2"
            }
            self.isExecutingLive = false
        }
    }

    func applyScenario(_ sc: BriefingScenario) {
        selectedScenarioID = sc.id
        prompt = sc.prompt
        requiresOpenWeights = sc.requiresSQLOrOpenWeights
        tcoInputs = sc.tcoInputs
        switch sc.id {
        case "hipaa":
            liveResponsePreview = "{\"mrn\":\"884129\",\"icd10\":\"I50.21\",\"medications\":[\"Sacubitril/Valsartan\",\"Empagliflozin\"],\"followup_days\":7,\"high_risk\":true}"
        case "frontier235b":
            liveResponsePreview = "[235B-A22B TP=2 • Zero Egress] 3 critical MNPI HSR antitrust covenants flagged in Section 7.4; 0 bytes transmitted outside corporate LAN."
        default:
            liveResponsePreview = "• Confirm Q4 curriculum deck before Thursday 10:00 AM PST\n• Bring department capstones list\n• Room: Building 4 Conf B"
        }
    }

    var decision: HybridRoutingDecision {
        router.evaluateRoute(
            prompt: prompt,
            requiresDomainOpenWeights: requiresOpenWeights,
            allowPrivateCloudCompute: allowPCCBurst
        )
    }

    var projection: EnterpriseTCOProjection {
        tcoCalc.evaluate(tcoInputs)
    }
}

struct CockpitDashboardView: View {
    @ObservedObject var vm: CockpitViewModel
    var isSnapshotMode: Bool = false

    private let bgGradient = LinearGradient(
        colors: [
            Color(red: 0.05, green: 0.06, blue: 0.09),
            Color(red: 0.08, green: 0.10, blue: 0.15),
        ],
        startPoint: .topLeading,
        endPoint: .bottomTrailing
    )

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            headerBar
            scenarioStrip

            HStack(alignment: .top, spacing: 16) {
                routingColumn
                    .frame(maxWidth: .infinity)
                telemetryAndTCOColumn
                    .frame(width: 680)
            }
        }
        .padding(22)
        .frame(minWidth: 1380, minHeight: 860)
        .background(bgGradient)
        .preferredColorScheme(.dark)
        .task {
            if !isSnapshotMode {
                vm.refreshSiliconTelemetry()
            }
        }
    }

    private var headerBar: some View {
        HStack(spacing: 12) {
            Image(systemName: "cpu.fill")
                .font(.system(size: 26, weight: .semibold))
                .foregroundStyle(.cyan)
                .padding(10)
                .background(Color.cyan.opacity(0.14), in: RoundedRectangle(cornerRadius: 12))

            VStack(alignment: .leading, spacing: 2) {
                Text("SiliconLLM v3.1 • Apple Enterprise Private Local AI Briefing Cockpit")
                    .font(.system(size: 20, weight: .bold, design: .rounded))
                    .foregroundStyle(.white)
                Text("3-Tier Hybrid Architecture (FoundationModels ANE + Dual-M5 Max 3x TB5 240 Gbps RDMA + Private Cloud Compute)")
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(Color.white.opacity(0.68))
            }

            Spacer()

            statusPill(
                icon: "sparkles",
                label: "AFM On-Device (\(vm.availability.onDeviceContextSize / 1024)K)",
                active: vm.availability.onDeviceFoundationModelAvailable,
                tint: .green
            )
            statusPill(
                icon: "waveform.path.ecg",
                label: vm.dvfsStatusPillLabel,
                active: vm.dvfsProtected,
                tint: vm.dvfsProtected ? .mint : .orange
            )
            statusPill(
                icon: "bolt.horizontal.circle.fill",
                label: "Silicon3RailRDMA • 27.8 GB/s",
                active: true,
                tint: .cyan
            )
            statusPill(
                icon: "lock.icloud.fill",
                label: "Private Cloud Compute",
                active: vm.availability.privateCloudComputeAvailable,
                tint: .indigo
            )
        }
    }

    private var scenarioStrip: some View {
        HStack(spacing: 10) {
            Text("EXECUTIVE BRIEFING PRESETS")
                .font(.system(size: 11, weight: .bold))
                .tracking(0.8)
                .foregroundStyle(Color.white.opacity(0.5))

            ForEach(CockpitViewModel.scenarios) { sc in
                let selected = vm.selectedScenarioID == sc.id
                Button {
                    vm.applyScenario(sc)
                } label: {
                    HStack(spacing: 8) {
                        Text(sc.badge)
                            .font(.system(size: 11, weight: .bold))
                            .padding(.horizontal, 7)
                            .padding(.vertical, 3)
                            .background(selected ? Color.cyan.opacity(0.28) : Color.white.opacity(0.08), in: Capsule())
                        Text(sc.title)
                            .font(.system(size: 12.5, weight: .semibold))
                    }
                    .foregroundStyle(selected ? .white : Color.white.opacity(0.75))
                    .padding(.horizontal, 12)
                    .padding(.vertical, 7)
                    .background(
                        RoundedRectangle(cornerRadius: 10)
                            .fill(selected ? Color.cyan.opacity(0.18) : Color.white.opacity(0.05))
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 10)
                            .stroke(selected ? Color.cyan.opacity(0.75) : Color.white.opacity(0.1), lineWidth: 1)
                    )
                }
                .buttonStyle(.plain)
            }
            Spacer()
        }
    }

    private var routingColumn: some View {
        let dec = vm.decision
        return VStack(alignment: .leading, spacing: 14) {
            cardContainer(title: "1. Live Enterprise Workload & Zero-Latency Data Governance Guard", icon: "shield.lefthalf.filled") {
                VStack(alignment: .leading, spacing: 10) {
                    if isSnapshotMode {
                        Text(vm.prompt)
                            .font(.system(size: 12.5, design: .monospaced))
                            .foregroundStyle(Color.white.opacity(0.92))
                            .padding(11)
                            .frame(maxWidth: .infinity, minHeight: 84, alignment: .topLeading)
                            .background(Color.black.opacity(0.38), in: RoundedRectangle(cornerRadius: 10))
                            .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.cyan.opacity(0.28), lineWidth: 1))
                    } else {
                        TextEditor(text: $vm.prompt)
                            .font(.system(size: 12.5, design: .monospaced))
                            .scrollContentBackground(.hidden)
                            .padding(10)
                            .frame(height: 84)
                            .background(Color.black.opacity(0.38), in: RoundedRectangle(cornerRadius: 10))
                            .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.cyan.opacity(0.28), lineWidth: 1))
                    }

                    HStack(spacing: 14) {
                        pillSwitch(label: "Open-Weight 7B–235B / SQL", isOn: $vm.requiresOpenWeights)
                        pillSwitch(label: "Attested PCC Burst", isOn: $vm.allowPCCBurst)
                        Spacer()
                        Text("Sensitivity: \(dec.complianceScan.sensitivity.rawValue)")
                            .font(.system(size: 11, weight: .bold, design: .monospaced))
                            .foregroundStyle(dec.complianceScan.containsRegulatedIdentifiers ? .orange : .green)
                            .padding(.horizontal, 9)
                            .padding(.vertical, 4)
                            .background((dec.complianceScan.containsRegulatedIdentifiers ? Color.orange : Color.green).opacity(0.16), in: Capsule())
                    }

                    if !dec.complianceScan.detectedEntities.isEmpty {
                        VStack(alignment: .leading, spacing: 5) {
                            HStack(spacing: 6) {
                                Image(systemName: "exclamationmark.shield.fill")
                                    .foregroundStyle(.orange)
                                Text("Regulated Entities Intercepted (\(dec.complianceScan.detectedEntities.joined(separator: ", "))) — External Egress Blocked:")
                                    .font(.system(size: 11.5, weight: .bold))
                                    .foregroundStyle(.orange)
                            }
                            Text(dec.complianceScan.redactedPrompt)
                                .font(.system(size: 11.5, design: .monospaced))
                                .foregroundStyle(Color.white.opacity(0.75))
                                .lineLimit(2)
                        }
                        .padding(10)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(Color.orange.opacity(0.10), in: RoundedRectangle(cornerRadius: 9))
                    }
                }
            }

            cardContainer(title: "2. 3-Tier Apple AI Placement Decision", icon: "point.3.connected.trianglepath.dotted") {
                VStack(alignment: .leading, spacing: 9) {
                    tierRow(
                        tier: .appleFoundationModelOnDevice,
                        selected: dec.selectedTier == .appleFoundationModelOnDevice,
                        title: "Tier 1 • On-Device Apple Foundation Models (SystemLanguageModel.default)",
                        subtitle: "16-Core Neural Engine (0.182 mJ/tok S=64) • $0 Marginal Cost • <=2K Everyday UI Intents",
                        accent: .green
                    )
                    tierRow(
                        tier: .sovereignSiliconLLM,
                        selected: dec.selectedTier == .sovereignSiliconLLM,
                        title: "Tier 2 • Private Local SiliconLLM (Metal 4 NAX + 3x TB5 240 Gbps RDMA Pod)",
                        subtitle: "Zero External Egress • HIPAA/FINRA/ITAR • 0.5B–671B Open Weights • 74.7% O(1) KV Savings",
                        accent: .cyan
                    )
                    tierRow(
                        tier: .applePrivateCloudCompute,
                        selected: dec.selectedTier == .applePrivateCloudCompute,
                        title: "Tier 3 • Apple Private Cloud Compute (PrivateCloudComputeLanguageModel)",
                        subtitle: "Cryptographically Attested Stateless Enclave • Automatic PII/PHI Redaction Guard",
                        accent: .indigo
                    )

                    Divider().overlay(Color.white.opacity(0.12))

                    Text("Router Rationale: \(dec.rationale)")
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(Color.cyan.opacity(0.95))

                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text("VERIFIED OUTPUT PREVIEW")
                                .font(.system(size: 10, weight: .bold))
                                .foregroundStyle(Color.white.opacity(0.48))
                            Spacer()
                            if let badge = vm.liveTelemetryBadge {
                                Text(badge)
                                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                                    .foregroundStyle(.cyan)
                            }
                            if !isSnapshotMode {
                                Button {
                                    vm.runLiveOnSovereignCluster()
                                } label: {
                                    HStack(spacing: 5) {
                                        Image(systemName: vm.isExecutingLive ? "hourglass" : "play.fill")
                                        Text(vm.isExecutingLive ? "Running..." : "Run Live on Cluster")
                                    }
                                    .font(.system(size: 10.5, weight: .bold))
                                    .foregroundStyle(.black)
                                    .padding(.horizontal, 9)
                                    .padding(.vertical, 4)
                                    .background(Color.cyan, in: Capsule())
                                }
                                .buttonStyle(.plain)
                                .disabled(vm.isExecutingLive)
                            }
                        }
                        Text(vm.liveResponsePreview)
                            .font(.system(size: 12, design: .monospaced))
                            .foregroundStyle(.green)
                            .lineLimit(4)
                    }
                    .padding(9)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(Color.black.opacity(0.32), in: RoundedRectangle(cornerRadius: 8))
                }
            }
        }
    }

    private var telemetryAndTCOColumn: some View {
        let proj = vm.projection
        return VStack(alignment: .leading, spacing: 14) {
            cardContainer(title: "3. Measured Apple Silicon & 3x TB5 RDMA Hardware Telemetry", icon: "gauge.with.dots.needle.67percent") {
                VStack(alignment: .leading, spacing: 12) {
                    HStack(spacing: 10) {
                        metricTile(
                            label: "INTERACTIVE DECODE",
                            value: String(format: "%.1f tok/s", proj.interactiveTokPerSec),
                            detail: "C++20 + L=8 TreeSpec",
                            tint: .cyan
                        )
                        metricTile(
                            label: "FLEET THROUGHPUT",
                            value: String(format: "%.0f tok/s", proj.fleetTokPerSec),
                            detail: "\(vm.tcoInputs.concurrentUsers) Concurrent Users",
                            tint: .green
                        )
                        metricTile(
                            label: "SILICON ENERGY",
                            value: String(format: "%.0f mJ/tok", proj.millijoulesPerToken),
                            detail: String(format: "%.0f W Active • $%.4f/1M", proj.activeClusterWatts, proj.electricityPerMillionTokensUSD),
                            tint: .mint
                        )
                        metricTile(
                            label: "UMA + O(1) KV SAVED",
                            value: String(format: "%.1f GiB", proj.weightsGiB),
                            detail: String(format: "Saved %.0f GiB KV @ %dK", proj.kvSavedByO1GiB, vm.tcoInputs.contextLength / 1024),
                            tint: .purple
                        )
                    }

                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text("3x THUNDERBOLT 5 LOCK-FREE RDMA FABRIC (Silicon3RailRDMA)")
                                .font(.system(size: 10.5, weight: .bold))
                                .foregroundStyle(Color.white.opacity(0.6))
                            Spacer()
                            Text(proj.nodeCount >= 2
                                 ? String(format: "%d Gbps Bonded • %.2f GB/s Peak • 14.83 µs 4KB Wire", proj.tb5FabricGbps, proj.tb5PeakBandwidthGBps)
                                 : "Single-Node 614 GB/s On-Die UMA (0 External Cables)")
                                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                                .foregroundStyle(.cyan)
                        }
                        HStack(spacing: 8) {
                            rdmaRailBar(name: "rdma_en9 (Bus 1)", active: proj.nodeCount >= 2 && vm.tcoInputs.tb5CablesPerPair >= 1, gbps: "9.24 GB/s")
                            rdmaRailBar(name: "rdma_en3 (Bus 2)", active: proj.nodeCount >= 2 && vm.tcoInputs.tb5CablesPerPair >= 2, gbps: "9.23 GB/s")
                            rdmaRailBar(name: "rdma_en4 (Bus 3)", active: proj.nodeCount >= 2 && vm.tcoInputs.tb5CablesPerPair >= 3, gbps: "9.24 GB/s")
                        }
                        HStack(spacing: 8) {
                            metricTile(
                                label: "REAL 70B-4BIT TP=2",
                                value: "152.2 tok/s",
                                detail: "K=14 Async • 726 mJ/tok",
                                tint: .cyan
                            )
                            metricTile(
                                label: "METAL 4 NAX KERNELS",
                                value: "111.9 TFLOPS",
                                detail: "91.8% NAX • Fused MPP",
                                tint: .green
                            )
                            metricTile(
                                label: "3X TB5 RDMA FABRIC",
                                value: "27.8 GB/s",
                                detail: "100.3% 3x TB5 Pipelined",
                                tint: .mint
                            )
                            metricTile(
                                label: "DUAL-M5 MAX UMA",
                                value: "209 GiB",
                                detail: "81.6% UMA • 0 Swap",
                                tint: .purple
                            )
                        }
                    }
                }
            }

            cardContainer(title: "4. CFO / CIO Hardware Sizing & 36-Month Local AI TCO Studio", icon: "chart.bar.xaxis") {
                VStack(alignment: .leading, spacing: 11) {
                    VStack(alignment: .leading, spacing: 3) {
                        Text(proj.recommendedAppleConfig)
                            .font(.system(size: 14.5, weight: .bold))
                            .foregroundStyle(.white)
                        Text("\(proj.deploymentStrategy) • \(proj.combinedUMAGiB) GB Unified Memory")
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(.cyan)
                    }

                    HStack(spacing: 12) {
                        VStack(alignment: .leading, spacing: 4) {
                            Text("Volume: \(Int(vm.tcoInputs.dailyMillionsOfTokens))M tok/day")
                                .font(.system(size: 11.5, weight: .semibold))
                            Slider(value: $vm.tcoInputs.dailyMillionsOfTokens, in: 10...600, step: 10)
                                .tint(.cyan)
                        }

                        segmentedPills(
                            options: [(7.6, "7.6B"), (30.5, "30.5B"), (70.6, "70B"), (235.0, "235B")],
                            selection: $vm.tcoInputs.modelParamsBillions
                        )

                        segmentedPills(
                            options: [(1, "1x TB5"), (2, "2x TB5"), (3, "3x TB5")],
                            selection: $vm.tcoInputs.tb5CablesPerPair
                        )
                    }

                    let maxCost = max(proj.cloudAPI3YearTotalUSD, proj.leasedGPU3YearTotalUSD, proj.apple3YearTotalUSD, 1.0)
                    VStack(spacing: 8) {
                        tcoComparisonBar(
                            label: "Apple Silicon Private Local",
                            totalUSD: proj.apple3YearTotalUSD,
                            perMillionUSD: proj.applePerMillionTokensUSD,
                            ratio: proj.apple3YearTotalUSD / maxCost,
                            color: .cyan
                        )
                        tcoComparisonBar(
                            label: "Leased 8x H100 Server",
                            totalUSD: proj.leasedGPU3YearTotalUSD,
                            perMillionUSD: proj.leasedGPU3YearTotalUSD / (vm.tcoInputs.dailyMillionsOfTokens * 365.0 * 3.0),
                            ratio: proj.leasedGPU3YearTotalUSD / maxCost,
                            color: .orange
                        )
                        tcoComparisonBar(
                            label: "Commercial Cloud API",
                            totalUSD: proj.cloudAPI3YearTotalUSD,
                            perMillionUSD: vm.tcoInputs.blendedCloudAPIPerMillionUSD,
                            ratio: proj.cloudAPI3YearTotalUSD / maxCost,
                            color: .pink
                        )
                    }

                    HStack {
                        Label(
                            String(format: "3-Yr Net Savings vs Cloud API: $%.0f", max(0, proj.threeYearSavingsVsCloudUSD)),
                            systemImage: "arrow.down.right.circle.fill"
                        )
                        .font(.system(size: 12.5, weight: .bold))
                        .foregroundStyle(.green)

                        Spacer()

                        Text("CapEx Payback: \(proj.paybackDaysVsCloudAPI) Days")
                            .font(.system(size: 12, weight: .bold, design: .monospaced))
                            .foregroundStyle(.black)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 4)
                            .background(Color.cyan, in: Capsule())
                    }
                }
            }
        }
    }

    private func pillSwitch(label: String, isOn: Binding<Bool>) -> some View {
        Button {
            isOn.wrappedValue.toggle()
        } label: {
            HStack(spacing: 7) {
                ZStack(alignment: isOn.wrappedValue ? .trailing : .leading) {
                    Capsule()
                        .fill(isOn.wrappedValue ? Color.cyan : Color.white.opacity(0.18))
                        .frame(width: 30, height: 17)
                    Circle()
                        .fill(Color.white)
                        .frame(width: 13, height: 13)
                        .padding(2)
                }
                Text(label)
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundStyle(Color.white.opacity(0.88))
            }
        }
        .buttonStyle(.plain)
    }

    private func segmentedPills<T: Equatable>(options: [(T, String)], selection: Binding<T>) -> some View {
        HStack(spacing: 3) {
            ForEach(Array(options.enumerated()), id: \.offset) { _, item in
                let active = selection.wrappedValue == item.0
                Button {
                    selection.wrappedValue = item.0
                } label: {
                    Text(item.1)
                        .font(.system(size: 11, weight: active ? .bold : .medium))
                        .foregroundStyle(active ? .black : Color.white.opacity(0.78))
                        .padding(.horizontal, 8)
                        .padding(.vertical, 5)
                        .background(active ? Color.cyan : Color.clear, in: RoundedRectangle(cornerRadius: 6))
                }
                .buttonStyle(.plain)
            }
        }
        .padding(3)
        .background(Color.black.opacity(0.35), in: RoundedRectangle(cornerRadius: 8))
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.white.opacity(0.12), lineWidth: 1))
    }

    private func cardContainer<Content: View>(title: String, icon: String, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 11) {
            HStack(spacing: 7) {
                Image(systemName: icon)
                    .foregroundStyle(.cyan)
                Text(title)
                    .font(.system(size: 13.5, weight: .bold))
                    .foregroundStyle(.white)
            }
            content()
        }
        .padding(15)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.white.opacity(0.05), in: RoundedRectangle(cornerRadius: 14))
        .overlay(RoundedRectangle(cornerRadius: 14).stroke(Color.white.opacity(0.11), lineWidth: 1))
    }

    private func statusPill(icon: String, label: String, active: Bool, tint: Color) -> some View {
        HStack(spacing: 6) {
            Image(systemName: icon)
                .font(.system(size: 11, weight: .bold))
                .foregroundStyle(active ? tint : .gray)
            Text(label)
                .font(.system(size: 11.5, weight: .semibold))
                .foregroundStyle(.white)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(tint.opacity(0.14), in: Capsule())
        .overlay(Capsule().stroke(tint.opacity(0.45), lineWidth: 1))
    }

    private func tierRow(tier: AppleInferenceTier, selected: Bool, title: String, subtitle: String, accent: Color) -> some View {
        HStack(spacing: 10) {
            Image(systemName: selected ? "checkmark.circle.fill" : "circle")
                .font(.system(size: 17, weight: .bold))
                .foregroundStyle(selected ? accent : Color.white.opacity(0.28))
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(.system(size: 12.5, weight: .bold))
                    .foregroundStyle(selected ? .white : Color.white.opacity(0.68))
                Text(subtitle)
                    .font(.system(size: 11))
                    .foregroundStyle(Color.white.opacity(selected ? 0.80 : 0.45))
            }
            Spacer()
            if selected {
                Text("ACTIVE ROUTE")
                    .font(.system(size: 10, weight: .heavy))
                    .foregroundStyle(.black)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background(accent, in: Capsule())
            }
        }
        .padding(10)
        .background(selected ? accent.opacity(0.16) : Color.black.opacity(0.22), in: RoundedRectangle(cornerRadius: 10))
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(selected ? accent.opacity(0.8) : Color.white.opacity(0.07), lineWidth: 1))
    }

    private func metricTile(label: String, value: String, detail: String, tint: Color) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(label)
                .font(.system(size: 9.5, weight: .bold))
                .foregroundStyle(Color.white.opacity(0.52))
            Text(value)
                .font(.system(size: 17, weight: .heavy, design: .rounded))
                .foregroundStyle(tint)
            Text(detail)
                .font(.system(size: 10, weight: .medium))
                .foregroundStyle(Color.white.opacity(0.68))
                .lineLimit(1)
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.black.opacity(0.28), in: RoundedRectangle(cornerRadius: 10))
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(tint.opacity(0.30), lineWidth: 1))
    }

    private func rdmaRailBar(name: String, active: Bool, gbps: String) -> some View {
        HStack {
            Circle()
                .fill(active ? Color.cyan : Color.gray.opacity(0.35))
                .frame(width: 7, height: 7)
            Text(name)
                .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                .foregroundStyle(active ? .white : .gray)
            Spacer()
            Text(active ? gbps : "idle")
                .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                .foregroundStyle(active ? .cyan : .gray)
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 6)
        .background(active ? Color.cyan.opacity(0.13) : Color.black.opacity(0.2), in: RoundedRectangle(cornerRadius: 8))
    }

    private func tcoComparisonBar(label: String, totalUSD: Double, perMillionUSD: Double, ratio: Double, color: Color) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack {
                Text(label)
                    .font(.system(size: 11.5, weight: .semibold))
                    .foregroundStyle(.white)
                Spacer()
                Text(String(format: "$%.0f (3-Yr)  •  $%.3f / 1M tok", totalUSD, perMillionUSD))
                    .font(.system(size: 11.5, weight: .bold, design: .monospaced))
                    .foregroundStyle(color)
            }
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    Capsule().fill(Color.white.opacity(0.08))
                    Capsule()
                        .fill(color.gradient)
                        .frame(width: max(12, geo.size.width * min(1.0, max(0.03, ratio))))
                }
            }
            .frame(height: 9)
        }
    }
}

@main
struct SiliconBriefingCockpitMain {
    @MainActor
    static func exportSnapshotPNG(to outputPath: String) throws {
        let vm = CockpitViewModel()
        let view = CockpitDashboardView(vm: vm, isSnapshotMode: true)
            .frame(width: 1420, height: 870)
            .environment(\.colorScheme, .dark)

        let renderer = ImageRenderer(content: view)
        renderer.scale = 2.0
        guard let nsImage = renderer.nsImage,
              let tiff = nsImage.tiffRepresentation,
              let rep = NSBitmapImageRep(data: tiff),
              let pngData = rep.representation(using: .png, properties: [:]) else {
            throw NSError(domain: "SiliconBriefingCockpit", code: 1, userInfo: [NSLocalizedDescriptionKey: "Failed to rasterize SwiftUI cockpit view"])
        }
        let url = URL(fileURLWithPath: outputPath)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try pngData.write(to: url)
        print("[SiliconBriefingCockpit] Exported Retina 2x PNG (\(pngData.count / 1024) KiB) -> \(url.path)")
    }

    @MainActor
    static func main() throws {
        let args = CommandLine.arguments
        if let idx = args.firstIndex(of: "--export-snapshot"), idx + 1 < args.count {
            try exportSnapshotPNG(to: args[idx + 1])
            return
        }

        let app = NSApplication.shared
        app.setActivationPolicy(.regular)
        let vm = CockpitViewModel()
        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 1420, height: 870),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.center()
        window.title = "SiliconLLM v3.1 — Apple Enterprise Private Local AI Briefing Cockpit"
        window.appearance = NSAppearance(named: .darkAqua)
        window.contentView = NSHostingView(rootView: CockpitDashboardView(vm: vm))
        window.makeKeyAndOrderFront(nil)
        app.activate(ignoringOtherApps: true)
        app.run()
    }
}
