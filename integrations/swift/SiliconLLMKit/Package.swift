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
        .testTarget(
            name: "SiliconLLMKitTests",
            dependencies: ["SiliconLLMKit"]
        )
    ]
)
