import Foundation

/// A square matrix of training signs. This is the only carrier input the model
/// needs; where the signs came from is not the trainer's business.
public struct SignMatrix: Sendable, Equatable {
    public let size: Int
    /// Row-major, `size * size`, `+1` or `-1`.
    public let signs: [Float]

    public init(size: Int, signs: [Float]) {
        precondition(size > 0 && signs.count == size * size, "signs must be size*size")
        self.size = size
        self.signs = signs
    }

    /// Parses rows of `+`/`-` (also accepts `1`/`0`, `#`/`.`).
    public init(rows: [String]) throws {
        let cleaned = rows
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
        guard let first = cleaned.first else { throw SignMatrixError.empty }
        let size = first.count
        guard cleaned.count == size else { throw SignMatrixError.notSquare }

        var signs: [Float] = []
        signs.reserveCapacity(size * size)
        for row in cleaned {
            guard row.count == size else { throw SignMatrixError.notSquare }
            for character in row {
                switch character {
                case "+", "1", "#": signs.append(1)
                case "-", "0", ".": signs.append(-1)
                default: throw SignMatrixError.badCharacter(character)
                }
            }
        }
        self.init(size: size, signs: signs)
    }

    public init(text: String) throws {
        try self.init(rows: text.split(separator: "\n", omittingEmptySubsequences: false).map(String.init))
    }

    public static func load(path: String) throws -> SignMatrix {
        try SignMatrix(text: String(contentsOfFile: path, encoding: .utf8))
    }

    public var text: String {
        (0..<size).map { y in
            String((0..<size).map { x in signs[y * size + x] < 0 ? "-" : "+" })
        }.joined(separator: "\n") + "\n"
    }

    public func save(to path: String) throws {
        try text.write(toFile: path, atomically: true, encoding: .utf8)
    }

    public var darkCount: Int { signs.filter { $0 < 0 }.count }

    /// Fraction of carrier weights whose sign disagrees with this matrix.
    public func signErrors(in weights: Weights) -> Double {
        let carrier = weights["carrier_w"]
        guard carrier.count == signs.count else { return 1 }
        let bad = zip(carrier, signs).filter { ($0 < 0) != ($1 < 0) }.count
        return Double(bad) / Double(signs.count)
    }
}

public enum SignMatrixError: Error, CustomStringConvertible {
    case empty
    case notSquare
    case badCharacter(Character)

    public var description: String {
        switch self {
        case .empty: return "sign matrix is empty"
        case .notSquare: return "sign matrix must be square"
        case .badCharacter(let c): return "unexpected sign character '\(c)'"
        }
    }
}
