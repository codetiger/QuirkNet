import Foundation
import CoreImage
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers

/// A QR symbol rendered at one boolean per module (quiet zone excluded).
public struct QRCode: Sendable {
    public let payload: String
    public let size: Int
    public let quietZone: Int
    /// Row-major, `size * size`, `true` = dark module.
    public let modules: [Bool]

    public var paddedSize: Int { size + 2 * quietZone }

    public init(payload: String, size: Int, quietZone: Int, modules: [Bool]) {
        precondition(modules.count == size * size)
        self.payload = payload
        self.size = size
        self.quietZone = quietZone
        self.modules = modules
    }

    /// Signed matrix with the quiet zone included: `+1` light, `-1` dark.
    public func signMatrix(darkIsNegative: Bool = true) -> [Float] {
        let n = paddedSize
        var out = [Float](repeating: 0, count: n * n)
        let dark: Float = darkIsNegative ? -1 : 1
        for y in 0..<n {
            for x in 0..<n {
                out[y * n + x] = isDark(x: x - quietZone, y: y - quietZone) ? dark : -dark
            }
        }
        return out
    }

    public func isDark(x: Int, y: Int) -> Bool {
        guard x >= 0, y >= 0, x < size, y < size else { return false }
        return modules[y * size + x]
    }

    /// Grayscale bitmap, `scale` pixels per module, quiet zone included.
    public func cgImage(scale: Int = 8) -> CGImage? {
        let n = paddedSize * scale
        var pixels = [UInt8](repeating: 255, count: n * n)
        for y in 0..<n {
            for x in 0..<n {
                if isDark(x: x / scale - quietZone, y: y / scale - quietZone) {
                    pixels[y * n + x] = 0
                }
            }
        }
        return pixels.withUnsafeMutableBytes { raw -> CGImage? in
            guard let ctx = CGContext(
                data: raw.baseAddress,
                width: n,
                height: n,
                bitsPerComponent: 8,
                bytesPerRow: n,
                space: CGColorSpaceCreateDeviceGray(),
                bitmapInfo: CGImageAlphaInfo.none.rawValue
            ) else { return nil }
            return ctx.makeImage()
        }
    }

    public func pngData(scale: Int = 8) -> Data? {
        guard let image = cgImage(scale: scale) else { return nil }
        let data = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(
            data, UTType.png.identifier as CFString, 1, nil
        ) else { return nil }
        CGImageDestinationAddImage(dest, image, nil)
        guard CGImageDestinationFinalize(dest) else { return nil }
        return data as Data
    }

    /// Decodes this symbol back to text using the system barcode reader.
    public func decodePayload() -> String? {
        guard let image = cgImage(scale: 8) else { return nil }
        return QRCode.read(ciImage: CIImage(cgImage: image))
    }

    public static func read(ciImage: CIImage) -> String? {
        let detector = CIDetector(
            ofType: CIDetectorTypeQRCode,
            context: nil,
            options: [CIDetectorAccuracy: CIDetectorAccuracyHigh]
        )
        guard let features = detector?.features(in: ciImage) else { return nil }
        for feature in features {
            if let qr = feature as? CIQRCodeFeature, let message = qr.messageString {
                return message
            }
        }
        return nil
    }

    public static func read(pngData: Data) -> String? {
        guard let source = CGImageSourceCreateWithData(pngData as CFData, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else { return nil }
        return read(ciImage: CIImage(cgImage: image))
    }
}

public enum QRGeneratorError: Error, CustomStringConvertible {
    case filterUnavailable
    case encodeFailed
    case unexpectedSize(Int, Int)
    case decodeMismatch(String?)

    public var description: String {
        switch self {
        case .filterUnavailable: return "CIQRCodeGenerator is unavailable"
        case .encodeFailed: return "CoreImage could not encode the QR payload"
        case .unexpectedSize(let w, let h): return "unexpected QR extent \(w)x\(h)"
        case .decodeMismatch(let got): return "generated QR did not decode back (got: \(got ?? "nil"))"
        }
    }
}

public enum QRGenerator {
    /// Builds a QR symbol and verifies it round-trips through the system decoder.
    public static func make(
        payload: String,
        correctionLevel: String = "H",
        quietZone: Int = 4
    ) throws -> QRCode {
        guard let filter = CIFilter(name: "CIQRCodeGenerator") else {
            throw QRGeneratorError.filterUnavailable
        }
        filter.setValue(Data(payload.utf8), forKey: "inputMessage")
        filter.setValue(correctionLevel, forKey: "inputCorrectionLevel")
        guard let output = filter.outputImage else { throw QRGeneratorError.encodeFailed }

        let w = Int(output.extent.width.rounded())
        let h = Int(output.extent.height.rounded())
        guard w == h, w > 0 else { throw QRGeneratorError.unexpectedSize(w, h) }

        let context = CIContext(options: [.useSoftwareRenderer: true])
        var buffer = [UInt8](repeating: 255, count: w * h)
        context.render(
            output,
            toBitmap: &buffer,
            rowBytes: w,
            bounds: CGRect(x: 0, y: 0, width: w, height: h),
            format: .L8,
            colorSpace: CGColorSpaceCreateDeviceGray()
        )

        // CoreImage pads the symbol with a white border; crop to the dark bounding box
        // (the three finder patterns guarantee it matches the true symbol extent).
        var minX = w, minY = h, maxX = -1, maxY = -1
        var lastDecoded: String?
        for flip in [false, true] {
            minX = w; minY = h; maxX = -1; maxY = -1
            for y in 0..<h {
                let sourceRow = flip ? (h - 1 - y) : y
                for x in 0..<w where buffer[sourceRow * w + x] < 128 {
                    if x < minX { minX = x }
                    if x > maxX { maxX = x }
                    if y < minY { minY = y }
                    if y > maxY { maxY = y }
                }
            }
            let side = maxX - minX + 1
            guard side > 0, side == (maxY - minY + 1) else { continue }

            var modules = [Bool](repeating: false, count: side * side)
            for y in 0..<side {
                let sourceRow = (flip ? (h - 1 - (y + minY)) : (y + minY))
                for x in 0..<side {
                    modules[y * side + x] = buffer[sourceRow * w + x + minX] < 128
                }
            }
            let code = QRCode(payload: payload, size: side, quietZone: quietZone, modules: modules)
            lastDecoded = code.decodePayload()
            if lastDecoded == payload { return code }
        }
        throw QRGeneratorError.decodeMismatch(lastDecoded)
    }
}
