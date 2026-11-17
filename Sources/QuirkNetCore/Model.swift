import Foundation

public struct ParamSpec: Sendable, Equatable {
    public let name: String
    public let shape: [Int]
    public var count: Int { shape.reduce(1, *) }

    /// Input width for He initialisation.
    public var fanIn: Int {
        if name.hasPrefix("conv") { return shape.dropFirst().reduce(1, *) }
        if shape.count == 2 { return shape[0] }
        return shape.dropFirst().reduce(1, *)
    }

    public init(name: String, shape: [Int]) {
        self.name = name
        self.shape = shape
    }
}

public struct Arch: Codable, Equatable, Sendable {
    public var c1: Int
    public var c2: Int
    public var c3: Int
    public var qr: Int
    public var classes: Int

    public init(c1: Int = 8, c2: Int = 16, c3: Int = 37, qr: Int = 37, classes: Int = 10) {
        self.c1 = c1
        self.c2 = c2
        self.c3 = c3
        self.qr = qr
        self.classes = classes
    }

    public var specs: [ParamSpec] {
        [
            ParamSpec(name: "conv1_w", shape: [c1, 1, 3, 3]),
            ParamSpec(name: "conv1_b", shape: [c1]),
            ParamSpec(name: "conv2_w", shape: [c2, c1, 3, 3]),
            ParamSpec(name: "conv2_b", shape: [c2]),
            ParamSpec(name: "conv3_w", shape: [c3, c2, 1, 1]),
            ParamSpec(name: "conv3_b", shape: [c3]),
            ParamSpec(name: "qr_w", shape: [qr, qr]),
            ParamSpec(name: "qr_b", shape: [qr]),
            ParamSpec(name: "head_w", shape: [qr, classes]),
            ParamSpec(name: "head_b", shape: [classes]),
        ]
    }

    public var totalParams: Int { specs.reduce(0) { $0 + $1.count } }

    /// Weight count that is not part of the QR carrier itself.
    public var scaffoldParams: Int { totalParams - qr * qr }
}

/// Named float arrays in a fixed order.
public struct Weights: Sendable {
    public var arrays: [String: [Float]]

    public init(arrays: [String: [Float]]) { self.arrays = arrays }

    public subscript(name: String) -> [Float] {
        get { arrays[name] ?? [] }
        set { arrays[name] = newValue }
    }
}

public enum Init {
    public static func he(count: Int, fanIn: Int, rng: inout SplitMix64, gain: Float = 1) -> [Float] {
        let std = (2.0 / Float(max(fanIn, 1))).squareRoot() * gain
        var out = [Float](repeating: 0, count: count)
        var i = 0
        while i < count {
            let u1 = max(rng.nextFloat(), 1e-7)
            let u2 = rng.nextFloat()
            let g = (-2 * log(u1)).squareRoot() * cos(2 * .pi * u2)
            out[i] = g * std
            i += 1
        }
        return out
    }

    public static func zeros(_ count: Int) -> [Float] {
        [Float](repeating: 0, count: count)
    }

    public static func makeWeights(arch: Arch, seed: UInt64) -> Weights {
        var rng = SplitMix64(seed: seed)
        var arrays: [String: [Float]] = [:]
        for spec in arch.specs {
            if spec.name.hasSuffix("_b") {
                arrays[spec.name] = zeros(spec.count)
            } else {
                arrays[spec.name] = he(count: spec.count, fanIn: spec.fanIn, rng: &rng)
            }
        }
        return Weights(arrays: arrays)
    }
}
