// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "SiliconLLMKit",
    platforms: [
        .macOS("27.0")
    ],
    products: [
        .library(
            name: "SiliconLLMKit",
            targets: ["SiliconLLMKit"]
        ),
        .executable(
            name: "silicon-hybrid-demo",
            targets: ["SiliconHybridDemo"]
        ),
        .executable(
            name: "silicon-cockpit",
            targets: ["SiliconBriefingCockpit"]
        )
    ],
    targets: [
        .target(
            name: "SiliconLLMKit"
        ),
        .executableTarget(
            name: "SiliconHybridDemo",
            dependencies: ["SiliconLLMKit"]
        ),
        .executableTarget(
            name: "SiliconBriefingCockpit",
            dependencies: ["SiliconLLMKit"]
        ),
        .testTarget(
            name: "SiliconLLMKitTests",
            dependencies: ["SiliconLLMKit"]
        )
    ]
)
