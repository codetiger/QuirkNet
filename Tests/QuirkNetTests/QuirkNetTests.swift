import XCTest
@testable import QuirkNetCore

final class QuirkNetTests: XCTestCase {
    func testSignMatrixRoundTrip() throws {
        let matrix = try SignMatrix(rows: ["+-+", "---", "+++"])
        XCTAssertEqual(matrix.size, 3)
        XCTAssertEqual(matrix.signs, [1, -1, 1, -1, -1, -1, 1, 1, 1])
        XCTAssertEqual(matrix.darkCount, 4)
        XCTAssertEqual(try SignMatrix(text: matrix.text), matrix)
    }

    func testSignMatrixRejectsNonSquare() {
        XCTAssertThrowsError(try SignMatrix(rows: ["+", "++"]))
        XCTAssertThrowsError(try SignMatrix(rows: ["+-", "+"]))
    }

    func testBase64FloatRoundTrip() throws {
        let values: [Float] = [0, 1, -1, 3.14159, -0.000001, 1000]
        let encoded = try JSONEncoder().encode(["v": Base64Floats(values)])
        let decoded = try JSONDecoder().decode([String: Base64Floats].self, from: encoded)
        XCTAssertEqual(decoded["v"]?.values, values)
    }

    /// The shipped model must reproduce the input sign matrix exactly.
    func testPublishedModelMatchesSigns() throws {
        let modelPath = "Model/quirknet.json"
        let signsPath = "signs.txt"
        guard FileManager.default.fileExists(atPath: modelPath),
              FileManager.default.fileExists(atPath: signsPath) else {
            throw XCTSkip("run `quirknet train --signs signs.txt` first")
        }
        let file = try JSONDecoder().decode(
            ModelFile.self,
            from: Data(contentsOf: URL(fileURLWithPath: modelPath))
        )
        let signs = try SignMatrix.load(path: signsPath)
        XCTAssertEqual(file.arch.carrier, signs.size)
        XCTAssertEqual(signs.signErrors(in: file.asWeights()), 0, accuracy: 1e-12)
    }
}
