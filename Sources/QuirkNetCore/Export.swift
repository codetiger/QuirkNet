import Foundation

/// Float arrays encoded as base64 little-endian Float32, small enough to ship to a browser.
public struct Base64Floats: Codable, Sendable {
    public var values: [Float]

    public init(_ values: [Float]) { self.values = values }

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        let text = try container.decode(String.self)
        guard let data = Data(base64Encoded: text), data.count % 4 == 0 else {
            throw DecodingError.dataCorruptedError(in: container, debugDescription: "bad float payload")
        }
        var out = [Float](repeating: 0, count: data.count / 4)
        _ = out.withUnsafeMutableBytes { dst in
            data.copyBytes(to: dst)
        }
        self.values = out
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        let data = values.withUnsafeBufferPointer { Data(buffer: $0) }
        try container.encode(data.base64EncodedString())
    }
}

public struct ModelFile: Codable, Sendable {
    public var format: String
    public var arch: Arch
    public var accuracy: Double
    public var params: Int
    public var carrierSparsity: Double
    public var weights: [String: Base64Floats]

    public init(arch: Arch, accuracy: Double, carrierSparsity: Double, weights: Weights) {
        self.format = "quirknet-v2"
        self.arch = arch
        self.accuracy = accuracy
        self.params = arch.totalParams
        self.carrierSparsity = carrierSparsity
        self.weights = weights.arrays.mapValues { Base64Floats($0) }
    }

    public func asWeights() -> Weights {
        Weights(arrays: weights.mapValues { $0.values })
    }

    public func jsonData() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        return try encoder.encode(self)
    }
}
