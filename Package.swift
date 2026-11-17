// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "QuirkNet",
    platforms: [.macOS(.v14)],
    products: [
        .executable(name: "quirknet", targets: ["quirknet"]),
        .library(name: "QuirkNetCore", targets: ["QuirkNetCore"]),
    ],
    targets: [
        .target(name: "QuirkNetCore"),
        .executableTarget(name: "quirknet", dependencies: ["QuirkNetCore"]),
        .testTarget(name: "QuirkNetTests", dependencies: ["QuirkNetCore"]),
    ]
)
