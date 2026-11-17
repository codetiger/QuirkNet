import Foundation

public struct QRInfo: Codable, Sendable {
    public var payload: String
    public var size: Int
    public var quietZone: Int
    public var padded: Int
    public var correctionLevel: String
    public var version: Int

    public init(qr: QRCode, correctionLevel: String = "H") {
        self.payload = qr.payload
        self.size = qr.size
        self.quietZone = qr.quietZone
        self.padded = qr.paddedSize
        self.correctionLevel = correctionLevel
        self.version = (qr.size - 17) / 4
    }
}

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
    public var qr: QRInfo
    public var accuracy: Double
    public var params: Int
    public var qrSparsity: Double
    public var weights: [String: Base64Floats]

    public init(arch: Arch, qr: QRCode, accuracy: Double, qrSparsity: Double, weights: Weights) {
        self.format = "quirknet-v1"
        self.arch = arch
        self.qr = QRInfo(qr: qr)
        self.accuracy = accuracy
        self.params = arch.totalParams
        self.qrSparsity = qrSparsity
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

public enum WeightImage {
    /// Rebuilds the QR symbol from the sign of the trained QR weight matrix.
    public static func symbol(from weights: Weights, like template: QRCode) -> QRCode {
        let n = template.paddedSize
        let w = weights["qr_w"]
        var modules = [Bool](repeating: false, count: template.size * template.size)
        for y in 0..<template.size {
            for x in 0..<template.size {
                let index = (y + template.quietZone) * n + (x + template.quietZone)
                modules[y * template.size + x] = w[index] < 0
            }
        }
        return QRCode(payload: template.payload, size: template.size,
                      quietZone: template.quietZone, modules: modules)
    }

    /// Fraction of modules that differ from the template (0 means a perfect symbol).
    public static func moduleError(from weights: Weights, template: QRCode) -> Double {
        let rebuilt = symbol(from: weights, like: template)
        let diff = zip(rebuilt.modules, template.modules).filter { $0 != $1 }.count
        return Double(diff) / Double(template.modules.count)
    }
}
