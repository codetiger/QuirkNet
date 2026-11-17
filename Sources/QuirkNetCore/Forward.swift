import Foundation

/// Pure-Swift reference forward pass. Mirrors the browser implementation exactly.
public struct CPUForward {
    public let arch: Arch
    public let w: Weights

    public init(arch: Arch, weights: Weights) {
        self.arch = arch
        self.w = weights
    }

    private func conv(_ input: [Float], inCh: Int, outCh: Int, side: Int,
                      kernel: Int, pad: Int, weight: [Float], bias: [Float]) -> [Float] {
        let outSide = side + 2 * pad - kernel + 1
        var out = [Float](repeating: 0, count: outCh * outSide * outSide)
        for oc in 0..<outCh {
            let wBase = oc * inCh * kernel * kernel
            for y in 0..<outSide {
                for x in 0..<outSide {
                    var sum = bias[oc]
                    for ic in 0..<inCh {
                        let inBase = ic * side * side
                        let wcBase = wBase + ic * kernel * kernel
                        for ky in 0..<kernel {
                            let iy = y + ky - pad
                            if iy < 0 || iy >= side { continue }
                            for kx in 0..<kernel {
                                let ix = x + kx - pad
                                if ix < 0 || ix >= side { continue }
                                sum += input[inBase + iy * side + ix] * weight[wcBase + ky * kernel + kx]
                            }
                        }
                    }
                    out[(oc * outSide + y) * outSide + x] = sum < 0 ? 0 : sum
                }
            }
        }
        return out
    }

    private func maxPool(_ input: [Float], channels: Int, side: Int) -> [Float] {
        let outSide = side / 2
        var out = [Float](repeating: 0, count: channels * outSide * outSide)
        for c in 0..<channels {
            let inBase = c * side * side
            let outBase = c * outSide * outSide
            for y in 0..<outSide {
                for x in 0..<outSide {
                    var m = -Float.greatestFiniteMagnitude
                    for dy in 0..<2 {
                        for dx in 0..<2 {
                            let v = input[inBase + (y * 2 + dy) * side + (x * 2 + dx)]
                            if v > m { m = v }
                        }
                    }
                    out[outBase + y * outSide + x] = m
                }
            }
        }
        return out
    }

    public func logits(_ image: [Float]) -> [Float] {
        let a = arch
        var h = conv(image, inCh: 1, outCh: a.c1, side: 28, kernel: 3, pad: 1,
                     weight: w["conv1_w"], bias: w["conv1_b"])
        h = maxPool(h, channels: a.c1, side: 28)                       // 14
        h = conv(h, inCh: a.c1, outCh: a.c2, side: 14, kernel: 3, pad: 1,
                 weight: w["conv2_w"], bias: w["conv2_b"])
        h = maxPool(h, channels: a.c2, side: 14)                       // 7
        h = conv(h, inCh: a.c2, outCh: a.c3, side: 7, kernel: 1, pad: 0,
                 weight: w["conv3_w"], bias: w["conv3_b"])

        // global average pool
        var g = [Float](repeating: 0, count: a.c3)
        let area = Float(49)
        for c in 0..<a.c3 {
            var s: Float = 0
            for i in 0..<49 { s += h[c * 49 + i] }
            g[c] = s / area
        }

        // carrier dense
        var z = [Float](repeating: 0, count: a.carrier)
        let qw = w["carrier_w"]
        for i in 0..<a.carrier {
            var s = w["carrier_b"][i]
            for j in 0..<a.carrier { s += g[j] * qw[j * a.carrier + i] }
            z[i] = s < 0 ? 0 : s
        }

        // head
        var out = [Float](repeating: 0, count: a.classes)
        let hw = w["head_w"]
        for o in 0..<a.classes {
            var s = w["head_b"][o]
            for i in 0..<a.carrier { s += z[i] * hw[i * a.classes + o] }
            out[o] = s
        }
        return out
    }

    public func probabilities(_ image: [Float]) -> [Float] {
        softmax(logits(image))
    }

    public func predict(_ image: [Float]) -> Int {
        var best = 0
        let l = logits(image)
        for i in 1..<l.count where l[i] > l[best] { best = i }
        return best
    }

    public static func softmax(_ values: [Float]) -> [Float] {
        let m = values.max() ?? 0
        let exps = values.map { exp($0 - m) }
        let s = exps.reduce(0, +)
        return exps.map { $0 / s }
    }

    public func softmax(_ values: [Float]) -> [Float] { Self.softmax(values) }
}

public enum Evaluation {
    public static func accuracy(arch: Arch, weights: Weights, on data: MNIST, limit: Int? = nil) -> Double {
        let net = CPUForward(arch: arch, weights: weights)
        let n = min(limit ?? data.count, data.count)
        var correct = 0
        for i in 0..<n {
            let start = i * 784
            let image = Array(data.images[start..<(start + 784)])
            if net.predict(image) == Int(data.labels[i]) { correct += 1 }
        }
        return Double(correct) / Double(n)
    }
}
