import XCTest
@testable import QuirkNetCore

final class QuirkNetTests: XCTestCase {
    func testQRCodeRoundTrips() throws {
        let qr = try QRGenerator.make(payload: "https://codetiger.in")
        XCTAssertEqual(qr.size, 29, "QR v3 is 29 modules")
        XCTAssertEqual(qr.paddedSize, 37)
        XCTAssertEqual(qr.decodePayload(), "https://codetiger.in")
    }

    func testQuietZoneIsLight() throws {
        let qr = try QRGenerator.make(payload: "https://codetiger.in")
        let signs = qr.signMatrix()
        for y in 0..<qr.quietZone {
            for x in 0..<qr.paddedSize {
                XCTAssertEqual(signs[y * qr.paddedSize + x], 1)
                XCTAssertEqual(signs[(qr.paddedSize - 1 - y) * qr.paddedSize + x], 1)
            }
        }
    }

    func testBase64FloatRoundTrip() throws {
        let values: [Float] = [0, 1, -1, 3.14159, -0.000001, 1000]
        let encoded = try JSONEncoder().encode(["v": Base64Floats(values)])
        let decoded = try JSONDecoder().decode([String: Base64Floats].self, from: encoded)
        XCTAssertEqual(decoded["v"]?.values, values)
    }

    /// The shipped model must contain a bit-perfect, scannable QR code.
    func testPublishedModelIsScannable() throws {
        let path = "Model/quirknet.json"
        guard FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("run `quirknet train` first")
        }
        let file = try JSONDecoder().decode(ModelFile.self, from: Data(contentsOf: URL(fileURLWithPath: path)))
        let qr = try QRGenerator.make(payload: file.qr.payload)
        let weights = file.asWeights()

        XCTAssertEqual(WeightImage.moduleError(from: weights, template: qr), 0, accuracy: 1e-12)
        XCTAssertEqual(WeightImage.symbol(from: weights, like: qr).decodePayload(), file.qr.payload)
        XCTAssertEqual(file.arch.qr, qr.paddedSize)
    }
}
