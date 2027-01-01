// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "KinoApp",
    platforms: [.macOS(.v14)],
    targets: [
        .executableTarget(name: "KinoApp", path: "Sources/KinoApp"),
        .testTarget(name: "KinoAppTests", dependencies: ["KinoApp"], path: "Tests/KinoAppTests"),
    ]
)
