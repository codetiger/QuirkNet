import Foundation

/// A loaded MNIST split, normalized to mean 0.1307 / std 0.3081.
public struct MNIST: Sendable {
    public static let imageSize = 28
    public static let pixelsPerImage = imageSize * imageSize

    public let images: [Float]   // count * 784, normalized
    public let labels: [UInt8]   // count
    public var count: Int { labels.count }

    public init(images: [Float], labels: [UInt8]) {
        precondition(images.count == labels.count * MNIST.pixelsPerImage)
        self.images = images
        self.labels = labels
    }

    public static func load(imagesPath: String, labelsPath: String) throws -> MNIST {
        let imageData = try Data(contentsOf: URL(fileURLWithPath: imagesPath))
        let labelData = try Data(contentsOf: URL(fileURLWithPath: labelsPath))

        guard let imageCount = readUInt32BE(imageData, at: 4),
              let rows = readUInt32BE(imageData, at: 8),
              let cols = readUInt32BE(imageData, at: 12),
              let labelCount = readUInt32BE(labelData, at: 4) else {
            throw MNISTError.badHeader
        }
        guard Int(rows) * Int(cols) == pixelsPerImage else { throw MNISTError.badGeometry }
        guard Int(imageCount) == Int(labelCount) else { throw MNISTError.countMismatch }

        let n = Int(imageCount)
        var images = [Float](repeating: 0, count: n * pixelsPerImage)
        let mean: Float = 0.1307
        let std: Float = 0.3081
        imageData.withUnsafeBytes { raw in
            let base = raw.baseAddress!.advanced(by: 16).assumingMemoryBound(to: UInt8.self)
            for i in 0..<(n * pixelsPerImage) {
                images[i] = (Float(base[i]) / 255.0 - mean) / std
            }
        }
        var labels = [UInt8](repeating: 0, count: n)
        labelData.withUnsafeBytes { raw in
            let base = raw.baseAddress!.advanced(by: 8).assumingMemoryBound(to: UInt8.self)
            for i in 0..<n { labels[i] = base[i] }
        }
        return MNIST(images: images, labels: labels)
    }

    private static func readUInt32BE(_ data: Data, at offset: Int) -> UInt32? {
        guard offset + 4 <= data.count else { return nil }
        return data.withUnsafeBytes { raw -> UInt32 in
            let p = raw.baseAddress!.advanced(by: offset).assumingMemoryBound(to: UInt8.self)
            return (UInt32(p[0]) << 24) | (UInt32(p[1]) << 16) | (UInt32(p[2]) << 8) | UInt32(p[3])
        }
    }
}

public enum MNISTError: Error, CustomStringConvertible {
    case badHeader
    case badGeometry
    case countMismatch

    public var description: String {
        switch self {
        case .badHeader: return "invalid MNIST index header"
        case .badGeometry: return "MNIST images are not 28x28"
        case .countMismatch: return "image and label counts differ"
        }
    }
}

/// Small, seedable RNG so sweeps are reproducible.
public struct SplitMix64: RandomNumberGenerator {
    private var state: UInt64
    public init(seed: UInt64) { self.state = seed }

    public mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }

    public mutating func nextFloat() -> Float {
        Float(next() >> 40) / Float(1 << 24)
    }
}
