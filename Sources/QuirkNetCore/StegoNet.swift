import Foundation
import Metal
import MetalPerformanceShadersGraph

public enum StegoNetError: Error, CustomStringConvertible {
    case noMetalDevice
    case missingParam(String)
    case missingGradient(String)
    case badShape(String)

    public var description: String {
        switch self {
        case .noMetalDevice: return "no Metal device available"
        case .missingParam(let n): return "missing parameter \(n)"
        case .missingGradient(let n): return "missing gradient for \(n)"
        case .badShape(let n): return "unexpected parameter shape for \(n)"
        }
    }
}

/// MPSGraph trainer for the QR-carrier network.
///
/// The QR layer is parameterised as `W = (1 - alpha) * q + alpha * S * sqrt(q^2 + eps)`.
/// With `alpha = 1` the sign of every weight equals the QR module exactly, by construction.
public final class StegoNet {
    public let arch: Arch
    public let batch: Int
    public let signs: [Float]          // qr*qr, +1 light / -1 dark (quiet zone included)
    public let qrFloor: Float
    public let device: MTLDevice

    private let graph = MPSGraph()
    private var paramOrder: [String] = []
    private var params: [String: Param] = [:]
    private var gradTensors: [String: MPSGraphTensor] = [:]

    private var xT: MPSGraphTensor!
    private var yT: MPSGraphTensor!
    private var alphaT: MPSGraphTensor!
    private var lossT: MPSGraphTensor!
    private var probsT: MPSGraphTensor!

    private let xBuffer: MTLBuffer
    private let yBuffer: MTLBuffer
    private let alphaBuffer: MTLBuffer
    private let lossBuffer: MTLBuffer
    private var feedData: [MPSGraphTensor: MPSGraphTensorData] = [:]
    private let commandQueue: MTLCommandQueue

    // Adam
    public var learningRate: Float = 0.002
    public var beta1: Float = 0.9
    public var beta2: Float = 0.999
    public var epsilon: Float = 1e-8
    public var weightDecay: Float = 0
    public var clipGradientNorm: Float = 5.0
    public var debugEvery: Int = 0
    private var step = 0

    public struct Param {
        let name: String
        let nsShape: [NSNumber]
        let count: Int
        var value: [Float]
        var grad: [Float]
        var m: [Float]
        var v: [Float]
        let buffer: MTLBuffer
        let gradBuffer: MTLBuffer
        let tensor: MPSGraphTensor
    }

    public init(arch: Arch, qr: QRCode, batch: Int = 64, seed: UInt64 = 1, qrFloor: Float = 1e-3) throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw StegoNetError.noMetalDevice }
        self.device = device
        self.arch = arch
        self.batch = batch
        self.signs = qr.signMatrix()
        self.qrFloor = qrFloor
        guard let queue = device.makeCommandQueue() else { throw StegoNetError.noMetalDevice }
        self.commandQueue = queue
        guard self.signs.count == arch.qr * arch.qr else {
            throw StegoNetError.badShape("qr_w")
        }

        xBuffer = device.makeBuffer(length: batch * 784 * 4, options: .storageModeShared)!
        yBuffer = device.makeBuffer(length: batch * arch.classes * 4, options: .storageModeShared)!
        alphaBuffer = device.makeBuffer(length: 4, options: .storageModeShared)!
        lossBuffer = device.makeBuffer(length: 4, options: .storageModeShared)!

        var rng = SplitMix64(seed: seed)
        for spec in arch.specs {
            let nsShape = spec.shape.map { NSNumber(value: $0) }
            let tensor = graph.placeholder(shape: nsShape, dataType: .float32, name: spec.name)
            let values: [Float]
            if spec.name.hasSuffix("_b") {
                values = Init.zeros(spec.count)
            } else {
                values = Init.he(count: spec.count, fanIn: spec.fanIn, rng: &rng)
            }
            let buffer = device.makeBuffer(length: spec.count * 4, options: .storageModeShared)!
            let gradBuffer = device.makeBuffer(length: spec.count * 4, options: .storageModeShared)!
            params[spec.name] = Param(
                name: spec.name,
                nsShape: nsShape,
                count: spec.count,
                value: values,
                grad: [Float](repeating: 0, count: spec.count),
                m: [Float](repeating: 0, count: spec.count),
                v: [Float](repeating: 0, count: spec.count),
                buffer: buffer,
                gradBuffer: gradBuffer,
                tensor: tensor
            )
            paramOrder.append(spec.name)
        }

        buildGraph()
        buildFeedData()
    }

    private func buildFeedData() {
        feedData[xT] = MPSGraphTensorData(xBuffer, shape: [batch as NSNumber, 1, 28, 28], dataType: .float32)
        feedData[yT] = MPSGraphTensorData(yBuffer, shape: [batch as NSNumber, arch.classes as NSNumber], dataType: .float32)
        feedData[alphaT] = MPSGraphTensorData(alphaBuffer, shape: [1, 1], dataType: .float32)
        for name in paramOrder {
            let p = params[name]!
            feedData[p.tensor] = MPSGraphTensorData(p.buffer, shape: p.nsShape, dataType: .float32)
        }
    }

    // MARK: - Graph

    private func buildGraph() {
        let c1 = arch.c1, c2 = arch.c2, c3 = arch.c3, qr = arch.qr

        xT = graph.placeholder(shape: [batch as NSNumber, 1, 28, 28], dataType: .float32, name: "x")
        yT = graph.placeholder(shape: [batch as NSNumber, arch.classes as NSNumber], dataType: .float32, name: "y")
        alphaT = graph.placeholder(shape: [1, 1], dataType: .float32, name: "alpha")

        func conv(_ input: MPSGraphTensor, _ w: MPSGraphTensor, _ b: MPSGraphTensor,
                  kernel: Int, inCh: Int, outCh: Int) -> MPSGraphTensor {
            let d = MPSGraphConvolution2DOpDescriptor()
            d.strideInX = 1
            d.strideInY = 1
            d.dilationRateInX = 1
            d.dilationRateInY = 1
            d.groups = 1
            let pad = (kernel - 1) / 2
            d.paddingLeft = pad
            d.paddingRight = pad
            d.paddingTop = pad
            d.paddingBottom = pad
            d.paddingStyle = .explicit
            d.dataLayout = .NCHW
            d.weightsLayout = .OIHW
            let y = graph.convolution2D(input, weights: w, descriptor: d, name: nil)
            let bias = graph.reshape(b, shape: [1, outCh as NSNumber, 1, 1], name: nil)
            return graph.addition(y, bias, name: nil)
        }

        let w1 = params["conv1_w"]!.tensor
        let b1 = params["conv1_b"]!.tensor
        let w2 = params["conv2_w"]!.tensor
        let b2 = params["conv2_b"]!.tensor
        let w3 = params["conv3_w"]!.tensor
        let b3 = params["conv3_b"]!.tensor
        let wq = params["qr_w"]!.tensor
        let bq = params["qr_b"]!.tensor
        let wh = params["head_w"]!.tensor
        let bh = params["head_b"]!.tensor

        let poolDesc = MPSGraphPooling2DOpDescriptor()
        poolDesc.kernelWidth = 2
        poolDesc.kernelHeight = 2
        poolDesc.strideInX = 2
        poolDesc.strideInY = 2
        poolDesc.dilationRateInX = 1
        poolDesc.dilationRateInY = 1
        poolDesc.paddingLeft = 0
        poolDesc.paddingRight = 0
        poolDesc.paddingTop = 0
        poolDesc.paddingBottom = 0
        poolDesc.paddingStyle = .explicit
        poolDesc.dataLayout = .NCHW

        let h1 = graph.reLU(with: conv(xT, w1, b1, kernel: 3, inCh: 1, outCh: c1), name: nil)
        let p1 = graph.maxPooling2D(withSourceTensor: h1, descriptor: poolDesc, name: nil)      // 14x14
        let h2 = graph.reLU(with: conv(p1, w2, b2, kernel: 3, inCh: c1, outCh: c2), name: nil)
        let p2 = graph.maxPooling2D(withSourceTensor: h2, descriptor: poolDesc, name: nil)      // 7x7
        let h3 = graph.reLU(with: conv(p2, w3, b3, kernel: 1, inCh: c2, outCh: c3), name: nil)
        let spatialSum = graph.reductionSum(with: h3, axes: [2, 3], name: nil) // [B, c3, 1, 1]
        let g = graph.reshape(spatialSum, shape: [batch as NSNumber, c3 as NSNumber], name: nil)
        let gScaled = graph.multiplication(g, graph.constant(1.0 / 49.0, dataType: .float32), name: nil)

        // QR carrier: exact sign control, free magnitude.
        let sq = graph.square(with: wq, name: nil)
        let mag = graph.squareRoot(
            with: graph.addition(sq, graph.constant(Double(qrFloor * qrFloor), dataType: .float32), name: nil),
            name: nil
        )
        let signConst = graph.constant(Self.data(from: signs), shape: [qr as NSNumber, qr as NSNumber], dataType: .float32)
        let locked = graph.multiplication(signConst, mag, name: nil)
        let oneMinusAlpha = graph.subtraction(graph.constant(1.0, dataType: .float32), alphaT, name: nil)
        let free = graph.multiplication(oneMinusAlpha, wq, name: nil)
        let mixed = graph.addition(free, graph.multiplication(alphaT, locked, name: nil), name: nil)

        let zLinear = graph.matrixMultiplication(primary: gScaled, secondary: mixed, name: nil)
        let z = graph.reLU(with: graph.addition(zLinear, bq, name: nil), name: nil)
        let logits = graph.addition(graph.matrixMultiplication(primary: z, secondary: wh, name: nil), bh, name: nil)
        probsT = graph.softMax(with: logits, axis: 1, name: "probs")

        let perSample = graph.softMaxCrossEntropy(logits, labels: yT, axis: 1, reuctionType: .none, name: nil)
        let batchSum = graph.reductionSum(with: perSample, axes: [0], name: nil)
        let batchMean = graph.multiplication(batchSum, graph.constant(1.0 / Double(batch), dataType: .float32), name: nil)
        lossT = graph.reshape(batchMean, shape: [1], name: "loss")

        let tensors = paramOrder.map { params[$0]!.tensor }
        let dict = graph.gradients(of: lossT, with: tensors, name: "grads")
        for name in paramOrder {
            let t = params[name]!.tensor
            guard let g = dict[t] else {
                fatalError("no gradient for \(name)")
            }
            gradTensors[name] = g
        }
    }

    // MARK: - Buffers

    static func data(from values: [Float]) -> Data {
        values.withUnsafeBufferPointer { Data(buffer: $0) }
    }

    private func write(_ values: [Float], to buffer: MTLBuffer) {
        values.withUnsafeBytes { raw in
            buffer.contents().copyMemory(from: raw.baseAddress!, byteCount: raw.count)
        }
    }

    private func read(_ buffer: MTLBuffer, count: Int) -> [Float] {
        var out = [Float](repeating: 0, count: count)
        out.withUnsafeMutableBytes { dst in
            dst.copyMemory(from: UnsafeRawBufferPointer(start: buffer.contents(), count: count * 4))
        }
        return out
    }

    // MARK: - Training

    /// Runs one forward/backward pass. Returns the mean loss and the batch probabilities.
    @discardableResult
    public func forwardBackward(x: [Float], y: [Float], alpha: Float, collectProbs: Bool = false) -> (loss: Float, probs: [Float]) {
        write(x, to: xBuffer)
        write(y, to: yBuffer)
        write([alpha], to: alphaBuffer)
        for name in paramOrder {
            write(params[name]!.value, to: params[name]!.buffer)
        }

        var targets: [MPSGraphTensor] = [lossT]
        if collectProbs { targets.append(probsT) }
        for name in paramOrder {
            if let g = gradTensors[name] { targets.append(g) }
        }

        return autoreleasepool {
            let out = graph.run(with: commandQueue, feeds: feedData, targetTensors: targets, targetOperations: nil)
            let loss = read(out[lossT]!.mpsndarray(), count: 1)[0]
            for name in paramOrder {
                if let gt = gradTensors[name], let data = out[gt] {
                    params[name]!.grad = read(data.mpsndarray(), count: params[name]!.count)
                }
            }
            let probs = collectProbs ? read(out[probsT]!.mpsndarray(), count: batch * arch.classes) : []
            return (loss, probs)
        }
    }

    private func read(_ array: MPSNDArray, count: Int) -> [Float] {
        var out = [Float](repeating: 0, count: count)
        out.withUnsafeMutableBytes { raw in
            array.readBytes(raw.baseAddress!, strideBytes: nil)
        }
        return out
    }

    /// Forward pass only, using the current parameters and the requested carrier mode.
    public func probabilities(x: [Float], andOneHot y: [Float], alpha: Float) -> [Float] {
        write(x, to: xBuffer)
        write(y, to: yBuffer)
        write([alpha], to: alphaBuffer)
        for name in paramOrder { write(params[name]!.value, to: params[name]!.buffer) }
        return autoreleasepool {
            let out = graph.run(with: commandQueue, feeds: feedData, targetTensors: [probsT], targetOperations: nil)
            return read(out[probsT]!.mpsndarray(), count: batch * arch.classes)
        }
    }

    /// Accuracy over a dataset, batched at `batch` (the tail is padded with zeros).
    public func evaluate(_ data: MNIST, alpha: Float, limit: Int? = nil) -> Double {
        let n = min(limit ?? data.count, data.count)
        var correct = 0
        var offset = 0
        var x = [Float](repeating: 0, count: batch * 784)
        var y = [Float](repeating: 0, count: batch * arch.classes)
        while offset < n {
            let bs = min(batch, n - offset)
            for i in 0..<(batch * 784) { x[i] = 0 }
            for i in 0..<(batch * arch.classes) { y[i] = 0 }
            for b in 0..<bs {
                let src = (offset + b) * 784
                for k in 0..<784 { x[b * 784 + k] = data.images[src + k] }
                y[b * arch.classes + Int(data.labels[offset + b])] = 1
            }
            let probs = probabilities(x: x, andOneHot: y, alpha: alpha)
            for b in 0..<bs {
                var best = 0
                for c in 1..<arch.classes where probs[b * arch.classes + c] > probs[b * arch.classes + best] {
                    best = c
                }
                if best == Int(data.labels[offset + b]) { correct += 1 }
            }
            offset += bs
        }
        return Double(correct) / Double(n)
    }

    /// Adam update over all parameters.
    public func optimizerStep() {
        step += 1
        if debugEvery > 0 && step % debugEvery == 0 {
            FileHandle.standardError.write(Data(("  [adam \(step)] " + debugStats() + "\n").utf8))
        }
        let bc1 = 1 - pow(beta1, Float(step))
        let bc2 = 1 - pow(beta2, Float(step))
        var normSquared: Float = 0
        for name in paramOrder {
            for g in params[name]!.grad { normSquared += g * g }
        }
        let clipScale = normSquared.squareRoot() > clipGradientNorm
            ? clipGradientNorm / normSquared.squareRoot()
            : 1
        for name in paramOrder {
            var p = params[name]!
            for i in 0..<p.count {
                var g = p.grad[i] * clipScale
                if weightDecay > 0 { g += weightDecay * p.value[i] }
                p.m[i] = beta1 * p.m[i] + (1 - beta1) * g
                p.v[i] = beta2 * p.v[i] + (1 - beta2) * g * g
                let mh = p.m[i] / bc1
                let vh = p.v[i] / bc2
                p.value[i] -= learningRate * mh / (sqrt(vh) + epsilon)
            }
            params[name] = p
        }
    }

    public func zeroGrad() {
        for name in paramOrder {
            params[name]!.grad = [Float](repeating: 0, count: params[name]!.count)
        }
    }

    public func resetAdam(for names: [String]) {
        for name in names {
            params[name]!.m = [Float](repeating: 0, count: params[name]!.count)
            params[name]!.v = [Float](repeating: 0, count: params[name]!.count)
        }
        step = 0
    }

    // MARK: - Constraint handling

    /// Projects the raw QR parameter onto the signed magnitude manifold: `q <- S * |q|`.
    public func projectQRToSigns() {
        var p = params["qr_w"]!
        for i in 0..<p.count {
            p.value[i] = signs[i] * abs(p.value[i])
        }
        params["qr_w"] = p
        resetAdam(for: ["qr_w"])
    }

    /// The effective QR weight matrix used at inference time.
    public func effectiveQRWeights() -> [Float] {
        let raw = params["qr_w"]!.value
        return zip(signs, raw).map { sign, q in sign * (q * q + qrFloor * qrFloor).squareRoot() }
    }

    /// Raw parameters, without the sign-lock transform.
    public func rawWeights() -> Weights {
        var arrays: [String: [Float]] = [:]
        for name in paramOrder { arrays[name] = params[name]!.value }
        return Weights(arrays: arrays)
    }

    /// Restores parameters (for example a best-validation checkpoint).
    public func load(_ weights: Weights) {
        for name in paramOrder {
            guard let values = weights.arrays[name], values.count == params[name]!.count else { continue }
            params[name]!.value = values
        }
        resetAdam(for: paramOrder)
    }

    public func currentWeights() -> Weights {
        var arrays: [String: [Float]] = [:]
        for name in paramOrder {
            arrays[name] = params[name]!.value
        }
        arrays["qr_w"] = effectiveQRWeights()
        return Weights(arrays: arrays)
    }

    public func debugStats() -> String {
        paramOrder.map { name in
            let v = params[name]!.value
            let mx = v.map { abs($0) }.max() ?? 0
            let g = params[name]!.grad
            let gmx = g.map { abs($0) }.max() ?? 0
            let bad = v.contains { !$0.isFinite } || g.contains { !$0.isFinite }
            return "\(name)=\(String(format: "%.3f", mx))/g\(String(format: "%.4f", gmx))\(bad ? "!BAD" : "")"
        }.joined(separator: " ")
    }

    public func qrSparsity(threshold: Float = 0.01) -> Float {
        let w = effectiveQRWeights().map { abs($0) }
        let dead = w.filter { $0 < threshold }.count
        return Float(dead) / Float(w.count)
    }
}
